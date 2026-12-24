"""生成和计时共用解码入口，区分热身、端到端计时和事后校验。"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import os
import statistics
import time

import torch

from .model import KVCache


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _digest(ids):
    return hashlib.sha256(ids.detach().cpu().long().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def generate(model, ids, count, *, eos_ids=(), prefill_chunk=512):
    if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
        raise ValueError("贪心生成要求单条非空提示")
    if count <= 0 or prefill_chunk <= 0:
        raise ValueError("生成长度和预填充分块大小必须为正")
    if ids.size(1) + count > model.cfg.max_position_embeddings:
        raise ValueError("提示词与生成长度之和超出上下文上限")
    cache = KVCache(ids.size(1) + count)
    for part in ids.split(prefill_chunk, dim=1):
        logits = model(part, cache)
    generated = []
    for step in range(count):
        token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(token)
        if eos_ids:
            # 交互路径在提前退出前检查一致性，防止只有一个 rank 提前结束。
            model.tp.check_tokens(token)
            if token.item() in eos_ids:
                break
        if step + 1 < count:
            logits = model(token, cache)
    return torch.cat(generated, dim=1)


@torch.no_grad()
def benchmark(model, source, ids, *, count=64, repeats=3, warmup=1, prefill_chunk=512,
              native=False):
    if warmup < 1 or repeats < 1:
        raise ValueError("至少需要一次预热和一次正式测量")
    device, tp = ids.device, model.tp
    cuda = device.type == "cuda"
    tp.check_tokens(ids)
    # 保证首次 JIT 与缓存建立不混入正式数据。每一轮都使用新 KV 缓存。
    for _ in range(warmup):
        preview = generate(model, ids, count, prefill_chunk=prefill_chunk)
        tp.check_tokens(preview)
        del preview
    rows = []
    for i in range(repeats):
        _sync(device)
        tp.barrier()
        _sync(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        result = generate(model, ids, count, prefill_chunk=prefill_chunk)
        _sync(device)
        seconds = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
        reserved = torch.cuda.max_memory_reserved(device) if cuda else None
        # 计时外才传输 token 和统计信息，取最慢 rank 耗时作为全局耗时。
        tp.check_tokens(result)
        measurements = tp.gather({"rank": tp.rank, "seconds": seconds, "peak_allocated": peak,
                                  "peak_reserved": reserved, "output_hash": _digest(result)})
        wall = max(m["seconds"] for m in measurements)
        rows.append({"trial": i + 1, "ranks": measurements, "seconds": wall, "tok_s": count / wall})
        del result

    hw = tp.gather({"rank": tp.rank, "name": torch.cuda.get_device_name(device) if cuda else "CPU",
                    "capability": list(torch.cuda.get_device_capability(device)) if cuda else None})
    return {
        "schema": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "hardware": hw,
        "arch_list": os.getenv("TORCH_CUDA_ARCH_LIST", "auto"), "tp": tp.size,
        "mode": source.mode, "config": asdict(model.cfg), "native": native,
        "w4_dispatch": model.w4_dispatch.describe() if getattr(model, "w4_dispatch", None) else None,
        "qkv_graph_layers": sum(
            layer.self_attn.qkv_graph is not None for layer in model.layers
        ),
        "expert_layout": model.expert_layout if model.cfg.is_moe else "dense",
        "residual_dtype": str(model.embed_tokens.weight.dtype), "group_size": source.meta.get("group_size"),
        "backend": model.backend, "softcap": model.softcap, "prefill_chunk": prefill_chunk,
        "weights_bytes": source.nbytes, "prompt_sha256": _digest(ids),
        "prompt_tokens": ids.size(1), "output_tokens": count, "warmup": warmup,
        "repeats": repeats, "median_tok_s": statistics.median(r["tok_s"] for r in rows),
        "cross_rank_match": True if tp.size > 1 else None,
        "calibration": source.meta.get("calibration"),
        "origin_bytes": source.meta.get("source_bytes", source.nbytes),
        "origin_name": source.meta.get("source_name", source.folder.name),
        "trials": rows,
    }
