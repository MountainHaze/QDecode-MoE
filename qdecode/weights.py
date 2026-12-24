"""按层、按 rank 读取本地 safetensors，避免每个进程先构造一份完整 32B 模型。"""

import json
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch
from safetensors import safe_open

from .config import ModelConfig
from .model import Decoder
from .parallel import COLUMN, ROW, Parallel

MANIFEST = "qdecode.json"
VERSION = 1


class Weights:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.cfg = ModelConfig.load(self.folder)
        manifest = self.folder / MANIFEST
        index = self.folder / "model.safetensors.index.json"
        if manifest.exists():
            self.meta = json.loads(manifest.read_text(encoding="utf-8"))
            if self.meta.get("version") != VERSION or self.meta.get("mode") not in (
                "w4a16", "w8a8", "fp8"
            ):
                raise ValueError("不支持的 QDecode 存档格式")
            self.files = self.meta["weight_map"]
        elif index.exists():
            self.meta = {"mode": "float"}
            self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            self.meta = {"mode": "float"}
            with safe_open(str(self.folder / "model.safetensors"), framework="pt") as f:
                self.files = {name: "model.safetensors" for name in f.keys()}
        for name in set(self.files.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"分片必须是本目录内的 safetensors 文件：{name}")
        self._opened = None
        self.mode = self.meta["mode"]
        self.group_size = self.meta.get("group_size", 128)

    @property
    def nbytes(self):
        return sum((self.folder / p).stat().st_size for p in set(self.files.values()))

    @contextmanager
    def layer_handles(self):
        """一层的数百个专家张量共享句柄，避免重复解析分片索引。"""
        if self._opened is not None:
            raise RuntimeError("不能嵌套分片会话")
        with ExitStack() as stack:
            self._opened = (stack, {})
            try:
                yield
            finally:
                self._opened = None

    def _reader(self, path):
        def create():
            return safe_open(str(path), framework="pt", device="cpu")
        if self._opened is None:
            return create()
        stack, opened = self._opened
        if path not in opened:
            opened[path] = stack.enter_context(create())
        return nullcontext(opened[path])

    def read(self, name, device, dtype=None, tp=None, dim=0):
        path = self.folder / self.files[name]
        with self._reader(path) as f:
            if tp is not None and tp.size > 1:
                view = f.get_slice(name)
                shape = view.get_shape()
                indices = [slice(None)] * len(shape)
                indices[dim] = slice(*tp.bounds(shape[dim]))
                t = view[tuple(indices)]
            else:
                t = f.get_tensor(name)
            # packed、零点、FP8 原始码值不得随计算精度一起转换。
            return t.to(device=device, dtype=dtype or t.dtype).contiguous()

    def linear(self, layer, name, tp, device, dtype, native):
        prefix = f"model.layers.{layer}.{name}."
        expert = name.startswith("mlp.experts.")
        axis_name = "mlp." + name.rsplit(".", 1)[-1] if expert else name
        column = axis_name in COLUMN
        if not column and axis_name not in ROW:
            raise KeyError(name)
        bias = self.cfg.attention_bias and name in COLUMN[:3]
        if self.mode == "float":
            weight = self.read(prefix + "weight", device, dtype, tp, 0 if column else 1)
            with torch.device("meta"):
                module = torch.nn.Linear(weight.size(1), weight.size(0), bias=bias)
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
            if bias:
                b = self.read(prefix + "bias", device, dtype, tp)
                module.bias = torch.nn.Parameter(b, requires_grad=False)
            return module

        from .quant import linear_from_state_dict

        is_w4 = self.mode == "w4a16"
        columns = ["packed", "scales", "zeros"] if is_w4 else ["qweight", "scales"]
        state = {}
        if is_w4 and not column and tp.size > 1:
            if name == ROW[0]:
                k = self.cfg.num_attention_heads * self.cfg.head_dim
            else:
                k = self.cfg.moe_intermediate_size if expert else self.cfg.intermediate_size
            tp.bounds(k)
            if (k // tp.size) % self.group_size or (k // tp.size) % 8:
                raise ValueError(f"{name} 的行分片必须与 INT4 字及量化组边界对齐")
        for key in columns + ["input_scale"] + (["bias"] if bias else []):
            # 列并行分割输出通道，行并行分割输入通道。W8/FP8 的逐行 scale 在行并行下复制。
            axis = None
            if column and key != "input_scale":
                axis = 0
            elif not column:
                if key == "input_scale":
                    axis = 0
                elif is_w4 or key == "qweight":
                    axis = 1
            state[key] = self.read(prefix + key, device, None, tp if axis is not None else None,
                                   0 if axis is None else axis)
        result = linear_from_state_dict(
            state, self.mode, group_size=self.group_size, use_cuda_kernel=native
        )
        if not column and not is_w4:
            result.input_tp = tp
        return result


@torch.no_grad()
def load_model(folder, device, tp=Parallel(), *, backend="auto", softcap=None, native=False,
               expert_layout="tp", w4_kernel="auto", w4_table=None):
    from .dispatch import W4Dispatch

    source = Weights(folder)
    cfg = source.cfg
    device = torch.device(device)
    if not native and (w4_kernel != "auto" or w4_table is not None):
        raise ValueError("指定 W4 内核或离线调优表时需要 --native")
    if w4_table is not None and w4_kernel != "auto":
        raise ValueError("--w4-table 只能用于 --w4-kernel auto")
    if native and (source.mode != "w4a16" or device.type != "cuda"):
        raise ValueError("--native 仅适用于 CUDA 上的 W4A16 权重")
    dispatch = W4Dispatch.from_file(w4_table, device) if w4_table else W4Dispatch(w4_kernel)
    cfg.check(tp.size, expert_layout)
    if source.mode == "float":
        dtype = torch.bfloat16 if cfg.is_moe else (
            torch.float16 if device.type == "cuda" else torch.float32
        )
    else:
        dtype = {"float16": torch.float16, "float32": torch.float32,
                 "bfloat16": torch.bfloat16}[source.meta["dtype"]]
        if native and dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("原生解码要求使用 FP16 或 BF16 权重存档")
        if cfg.is_moe and (source.mode != "w4a16" or dtype != torch.bfloat16):
            raise ValueError("Qwen3 MoE 的存档必须使用 W4A16 和 BF16 残差路径")
    with torch.device("meta"):
        model = Decoder(cfg, tp, backend, softcap, expert_layout=expert_layout)
    model.w4_dispatch = dispatch if native else None

    def param(key):
        return torch.nn.Parameter(source.read(key, device, dtype), requires_grad=False)

    model.embed_tokens.weight = param("model.embed_tokens.weight")
    model.norm.weight = param("model.norm.weight")
    model.lm_head.weight = model.embed_tokens.weight if cfg.tie_word_embeddings else param("lm_head.weight")
    if model.embed_tokens.weight.shape != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError("词表和 embedding 维度不一致")
    for i, layer in enumerate(model.layers):
        # EP 只枚举本卡持有的全局专家编号，不能再把单个专家切成两半。
        with source.layer_handles():
            prefix = f"model.layers.{i}."
            norms = ["input_layernorm", "post_attention_layernorm"]
            if cfg.is_moe:
                norms.extend(["self_attn.q_norm", "self_attn.k_norm", "mlp.gate"])
            for name in norms:
                target = layer.get_submodule(name)
                value = param(prefix + name + ".weight")
                if target.weight.shape != value.shape:
                    raise ValueError(f"{prefix}{name} 的权重尺寸不匹配")
                target.weight = value

            names = list(COLUMN[:3]) + [ROW[0]]
            if cfg.is_moe:
                names.extend(f"mlp.experts.{idx}.{proj}" for idx in layer.mlp.experts
                             for proj in ("gate_proj", "up_proj", "down_proj"))
            else:
                names.extend((*COLUMN[3:], ROW[1]))
            for name in names:
                parent, attr = name.rsplit(".", 1)
                target = layer.get_submodule(parent)
                ref = getattr(target, attr)
                full_expert = expert_layout == "ep" and name.startswith("mlp.experts.")
                shard = Parallel() if full_expert else tp
                module = source.linear(i, name, shard, device, dtype, native)
                if native:
                    module.dispatch = dispatch
                if (module.in_features, module.out_features) != (ref.in_features, ref.out_features):
                    raise ValueError(f"第 {i} 层 {name} 分片形状错误")
                setattr(target, attr, module)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("存在未加载的权重")
    return model.eval(), source
