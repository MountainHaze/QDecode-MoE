"""按层、按 rank 读取本地 safetensors，避免每个进程先构造一份完整 32B 模型。"""

import json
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
        self.mode = self.meta["mode"]
        self.group_size = self.meta.get("group_size", 128)

    @property
    def nbytes(self):
        return sum((self.folder / p).stat().st_size for p in set(self.files.values()))

    def read(self, name, device, dtype=None, tp=None, dim=0):
        path = self.folder / self.files[name]
        with safe_open(str(path), framework="pt", device="cpu") as f:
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
        column = name in COLUMN
        if not column and name not in ROW:
            raise KeyError(name)
        bias = name in COLUMN[:3]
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
            k = self.cfg.hidden_size if name == ROW[0] else self.cfg.intermediate_size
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
def load_model(folder, device, tp=Parallel(), *, backend="auto", softcap=None, native=False):
    source = Weights(folder)
    cfg = source.cfg
    device = torch.device(device)
    if native and (source.mode != "w4a16" or device.type != "cuda"):
        raise ValueError("--native 仅适用于 CUDA 上的 W4A16 权重")
    if source.mode == "float":
        dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        dtype = {"float16": torch.float16, "float32": torch.float32}[source.meta["dtype"]]
        if native and dtype != torch.float16:
            raise ValueError("原生解码需要在 FP16 精度下导出的 W4A16 存档")
    with torch.device("meta"):
        model = Decoder(cfg, tp, backend, softcap)

    def param(key):
        return torch.nn.Parameter(source.read(key, device, dtype), requires_grad=False)

    model.embed_tokens.weight = param("model.embed_tokens.weight")
    model.norm.weight = param("model.norm.weight")
    model.lm_head.weight = model.embed_tokens.weight if cfg.tie_word_embeddings else param("lm_head.weight")
    if model.embed_tokens.weight.shape != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError("词表和 embedding 维度不一致")
    for i, layer in enumerate(model.layers):
        for key in ("input_layernorm", "post_attention_layernorm"):
            getattr(layer, key).weight = param(f"model.layers.{i}.{key}.weight")
        for name in COLUMN + ROW:
            parent, attr = name.split(".")
            target = getattr(layer, parent)
            ref = getattr(target, attr)
            module = source.linear(i, name, tp, device, dtype, native)
            if (module.in_features, module.out_features) != (ref.in_features, ref.out_features):
                raise ValueError(f"第 {i} 层 {name} 分片形状错误")
            setattr(target, attr, module)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("存在未加载的权重")
    return model.eval(), source
