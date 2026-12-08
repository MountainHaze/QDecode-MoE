"""逐层校准和无损分片导出。代理数据只来自用户指定的本地文本。"""

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from .model import Block, rope_table
from .parallel import COLUMN, ROW
from .quant import quantize_linear
from .weights import MANIFEST, VERSION, Weights


def calibration_tokens(tokenizer, path, samples=128, length=512):
    if samples < 1 or length < 1:
        raise ValueError("校准维度必须为正")
    # 顺序拼接到所需长度，不用重复填充或虚构随机语料。
    count = samples * length
    values = []
    with Path(path).open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                values.extend(tokenizer.encode(line, add_special_tokens=False))
            if len(values) >= count:
                break
    if len(values) < count:
        raise ValueError(f"校准需要 {count} 个 token，实际仅有 {len(values)} 个")
    return torch.tensor(values[:count], dtype=torch.long).reshape(samples, length)


def observe_layer(layer, hidden, cfg, device, batch_size, rows, backend):
    # q/k/v 的输入相同，gate/up 的输入也相同，四个采样点即可覆盖七个投影。
    sites = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
    reservoir = {key: [] for key in sites}
    n, length, _ = hidden.shape
    table = rope_table(cfg, 0, length, device, hidden.dtype)
    indices = None

    def hook_for(name):
        def collect(module, args):
            x = args[0].reshape(-1, args[0].size(-1))
            reservoir[name].append(x.index_select(0, indices).cpu())
        return collect

    # 均匀取样。hook 先复制输入，再用原精度输出覆盖主机内存中的同一批。
    selected = torch.linspace(0, n * length - 1, min(rows, n * length), dtype=torch.float64).long()
    hooks = [layer.get_submodule(s).register_forward_pre_hook(hook_for(s)) for s in sites]
    try:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            lo, hi = start * length, end * length
            indices = (selected[(selected >= lo) & (selected < hi)] - lo).to(device)
            y = layer(hidden[start:end].to(device), table, backend=backend)
            hidden[start:end].copy_(y)
    finally:
        for h in hooks:
            h.remove()
    result = {key: torch.cat(parts, dim=0) for key, parts in reservoir.items()}
    result["self_attn.k_proj"] = result["self_attn.v_proj"] = result["self_attn.q_proj"]
    result["mlp.up_proj"] = result["mlp.gate_proj"]
    return result


def _write_shard(directory, filename, tensors, mapping):
    if mapping.keys() & tensors.keys():
        raise ValueError("导出时权重重名")
    save_file({k: t.detach().cpu().contiguous() for k, t in tensors.items()}, str(directory / filename))
    mapping.update({k: filename for k in tensors})


def verify_coverage(coverage, cfg, nrows):
    """所有专家，包括路由零命中的专家，都必须获得同样多的校准输入。"""
    experts = coverage["experts"]
    if set(experts) != {str(i) for i in range(cfg.num_experts)}:
        raise ValueError("全专家校准缺少专家编号")
    for idx, item in experts.items():
        if item["statistics_rows"] != nrows or item["down_statistics_rows"] != nrows:
            raise ValueError(f"专家 {idx} 未完成全样本校准")


@torch.inference_mode()
def export_model(source_dir, out, ids, *, mode="w4a16", group_size=128, device="cuda",
                 batch_size=1, rows=256, backend="auto", chunk_rows=256):
    source = Weights(source_dir)
    if source.mode != "float":
        raise ValueError("量化必须从浮点模型开始")
    cfg = source.cfg
    if ids.ndim != 2 or min(*ids.shape, group_size, batch_size, rows, chunk_rows) <= 0:
        raise ValueError("请输入非空的二维校准 token 和正数参数")
    if ids.size(1) > cfg.max_position_embeddings or ids.min() < 0 or ids.max() >= cfg.vocab_size:
        raise ValueError("校准 token 超过模型允许的范围")
    if mode not in ("w4a16", "w8a8", "fp8"):
        raise ValueError("不支持的量化模式")
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("导出使用单个进程，导出完成后可用 torchrun 加载同一份权重")
    device = torch.device(device)
    rows = min(rows, 256)
    if cfg.is_moe and mode != "w4a16":
        raise ValueError("Qwen3 MoE 导出采用 W4A16。其他精度参考路径适用于稠密模型")
    dtype = torch.bfloat16 if cfg.is_moe else (torch.float16 if device.type == "cuda" else torch.float32)
    expert_coverage = {}
    target = Path(out).resolve()
    if target.exists():
        raise FileExistsError(f"请指定尚不存在的输出目录，避免覆盖已有权重：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    # 未完成的临时目录不作为可加载模型发布，发生异常时只清理本次临时输出。
    with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        base = ["model.embed_tokens.weight", "model.norm.weight"]
        if not cfg.tie_word_embeddings:
            base.append("lm_head.weight")
        for j, key in enumerate(base):
            t = source.read(key, "cpu", dtype)
            _write_shard(folder, f"shared-{j}.safetensors", {key: t}, index)
            if j == 0:
                hidden = torch.nn.functional.embedding(ids.cpu(), t)
            del t

        for i in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{i}."
            with torch.device("meta"):
                block = Block(cfg)
            with source.layer_handles():
                state = {k: source.read(prefix + k, device, dtype) for k in block.state_dict()}
            block.load_state_dict(state, assign=True, strict=True)
            del state
            if cfg.is_moe:
                from .moe_calibration import quantize_moe_layer
                packed, coverage = quantize_moe_layer(
                    block.eval(), hidden, cfg, device, group_size=group_size,
                    batch_size=batch_size, backend=backend, chunk_rows=chunk_rows,
                )
                verify_coverage(coverage, cfg, ids.numel())
                expert_coverage[str(i)] = coverage
                tensors = {prefix + key: value for key, value in packed.items()}
                del packed
            else:
                acts = observe_layer(block.eval(), hidden, cfg, device, batch_size, rows, backend)
                tensors = {prefix + name: t.cpu() for name, t in block.state_dict().items()
                           if name in ("input_layernorm.weight", "post_attention_layernorm.weight")}
                for name in COLUMN + ROW:
                    quant = quantize_linear(block.get_submodule(name), mode,
                                            calibration=acts[name].to(device), group_size=group_size)
                    tensors.update({prefix + name + "." + k: v.cpu() for k, v in quant.state_dict().items()})
                    del quant
                del acts
            _write_shard(folder, f"layer-{i:04d}.safetensors", tensors, index)
            del block, tensors
            print(f"已导出 {i+1}/{cfg.num_hidden_layers} 层", flush=True)

        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                     "special_tokens_map.json", "generation_config.json", "chat_template.jinja",
                     "added_tokens.json"):
            if (source.folder / name).is_file():
                shutil.copyfile(source.folder / name, folder / name)
        manifest = {
            "version": VERSION, "mode": mode, "group_size": group_size,
            "dtype": str(dtype).split(".")[-1], "weight_map": index,
            "source_bytes": source.nbytes, "source_name": source.folder.name,
            "calibration": {"shape": list(ids.shape),
                            "rows_per_projection": 0 if mode == "fp8" else min(rows, ids.numel()),
                            "ids_sha256": hashlib.sha256(ids.contiguous().cpu().numpy().tobytes()).hexdigest()},
        }
        if cfg.is_moe:
            # 明细单独保存，避免把数千个专家的统计数据复制到每次推理日志。
            evidence = "expert-coverage.json"
            (folder / evidence).write_text(json.dumps(expert_coverage, indent=2), encoding="utf-8")
            manifest["calibration"].update({
                "rows_per_projection": ids.numel(), "routing": "all-experts",
                "search_rows": expert_coverage["0"]["search_rows"],
                "experts_per_layer": cfg.num_experts, "layers": cfg.num_hidden_layers,
                "chunk_rows": chunk_rows, "coverage_file": evidence,
            })
        (folder / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        folder.rename(target)
    return target
