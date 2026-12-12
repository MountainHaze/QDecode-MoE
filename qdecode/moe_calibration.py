"""Qwen3-MoE 流式校准。层间仍按实际路由前向，量化统计覆盖所有专家。"""

from bisect import bisect_left

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import rope_table
from .quant import quantize_w4_with_stats


class _Coverage:
    """只累计绝对值和；每条序列留一行供候选缩放打分，位置按样本编号分散。"""

    def __init__(self, samples: int, length: int, width: int, device, dtype):
        self.total = samples * length
        self.seen = 0
        self.selected = 0
        self.targets = [
            i * length + ((2 * i + 1) * length) // (2 * samples) for i in range(samples)
        ]
        self.sums = torch.zeros(width, device=device, dtype=torch.float32)
        self.probes = torch.empty((samples, width), dtype=dtype, device="cpu")

    def add(self, rows: Tensor) -> None:
        """输入顺序固定为序列优先、位置次之，分块可跨越序列边界。"""
        end = self.seen + rows.size(0)
        if rows.ndim != 2 or rows.size(1) != self.sums.numel() or end > self.total:
            raise ValueError("校准输入形状或累计行数不符")
        self.sums.add_(rows.float().abs().sum(dim=0))
        stop = bisect_left(self.targets, end, lo=self.selected)
        if stop > self.selected:
            local = [i - self.seen for i in self.targets[self.selected : stop]]
            idx = torch.tensor(local, dtype=torch.long, device=rows.device)
            self.probes[self.selected : stop].copy_(rows.index_select(0, idx))
            self.selected = stop
        self.seen = end

    def mean_abs(self) -> Tensor:
        if self.seen != self.total or self.selected != len(self.targets):
            raise RuntimeError("校准行或代表位置覆盖不完整")
        if not torch.isfinite(self.sums).all():
            raise ValueError("校准激活包含非有限值或统计量溢出")
        return self.sums / self.seen

    def report(self) -> dict:
        return {"statistics_rows": self.seen, "search_rows": self.selected}


def _observe(block, hidden, cfg, device, batch_size, backend, chunk_rows):
    samples, length, width = hidden.shape
    attn = block.self_attn
    qkv = _Coverage(samples, length, width, device, hidden.dtype)
    out = _Coverage(samples, length, attn.o_proj.in_features, device, hidden.dtype)
    common = _Coverage(samples, length, width, device, hidden.dtype)
    # 只缓存一份归一化后的专家输入。原 hidden 会被真实的稀疏前向结果逐批覆盖。
    saved = torch.empty((samples * length, width), dtype=hidden.dtype, device="cpu")

    def observe(stats, keep=False):
        def hook(_module, args):
            x = args[0].flatten(0, 1) if args[0].ndim == 3 else args[0]
            if keep:
                saved[stats.seen : stats.seen + len(x)].copy_(x)
            for part in x.split(chunk_rows):
                stats.add(part)

        return hook

    table = rope_table(cfg, 0, length, device, hidden.dtype)
    handles = [
        attn.q_proj.register_forward_pre_hook(observe(qkv)),
        attn.o_proj.register_forward_pre_hook(observe(out)),
        block.mlp.register_forward_pre_hook(observe(common, keep=True)),
    ]
    try:
        for start in range(0, samples, batch_size):
            batch = hidden[start : start + batch_size]
            y = block(batch.to(device), table, backend=backend)
            batch.copy_(y)
            del y
    finally:
        for handle in handles:
            handle.remove()
    return qkv, out, common, saved


@torch.no_grad()
def quantize_moe_layer(
    block,
    hidden: Tensor,
    cfg,
    device,
    *,
    group_size: int,
    batch_size: int,
    backend: str,
    chunk_rows: int = 256,
) -> tuple[dict[str, Tensor], dict]:
    """量化一个未分片的浮点层，原地更新 CPU hidden，返回层内 CPU 权重和覆盖记录。"""
    if not cfg.is_moe:
        raise ValueError("全专家校准只接受 MoE 层")
    for size in (batch_size, chunk_rows, group_size):
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError("batch_size、chunk_rows、group_size 必须是正整数")
    if (
        hidden.ndim != 3 or not hidden.numel() or hidden.device.type != "cpu"
        or hidden.size(-1) != cfg.hidden_size or hidden.dtype != block.input_layernorm.weight.dtype
    ):
        raise ValueError("hidden 必须是与浮点层同精度的非空 CPU 张量 [样本数, 长度, 隐藏宽度]")
    experts = block.mlp.experts
    if set(experts.keys()) != {str(i) for i in range(cfg.num_experts)} or any(
        expert.down_proj.in_features != cfg.moe_intermediate_size for expert in experts.values()
    ):
        raise ValueError("校准需要全部专家和完整中间维度，请勿传入 EP 或 TP 分片")

    samples, length, _ = hidden.shape
    qkv, out, common, saved = _observe(
        block, hidden, cfg, device, batch_size, backend, chunk_rows
    )
    state = {}
    projected = set()

    def export(name, stats, mean):
        # 投影逐一导出到主机，不把所有专家的量化副本保留在设备端。
        module = quantize_w4_with_stats(
            block.get_submodule(name), mean, stats.probes,
            group_size=group_size, chunk_rows=chunk_rows,
        )
        for key, value in module.state_dict().items():
            state[f"{name}.{key}"] = value.cpu().contiguous()
        projected.add(name)

    # Q/K/V 的校准输入相同，各自独立搜索缩放。O 使用 attention 的实际输出。
    qkv_mean = qkv.mean_abs()
    for name in ("q_proj", "k_proj", "v_proj"):
        export("self_attn." + name, qkv, qkv_mean)
    export("self_attn.o_proj", out, out.mean_abs())
    common_mean = common.mean_abs()
    attention_counts = {
        name: qkv.report() for name in ("q_proj", "k_proj", "v_proj")
    }
    attention_counts["o_proj"] = out.report()

    counts = {}
    for expert_id, expert in experts.items():
        prefix = f"mlp.experts.{expert_id}."
        export(prefix + "gate_proj", common, common_mean)
        export(prefix + "up_proj", common, common_mean)
        # 这里不经过路由器。每个专家都处理全部样本的每个位置，即便未获一次路由。
        down = _Coverage(samples, length, expert.down_proj.in_features, device, hidden.dtype)
        for start in range(0, len(saved), chunk_rows):
            x = saved[start : start + chunk_rows].to(device)
            gated = F.silu(expert.gate_proj(x)) * expert.up_proj(x)
            down.add(gated)
            del x, gated
        export(prefix + "down_proj", down, down.mean_abs())
        counts[expert_id] = {
            **common.report(),
            "down_statistics_rows": down.seen,
            "down_search_rows": down.selected,
        }
        del down

    # 保留路由器和所有归一化权重，包括注意力中的 q_norm / k_norm。
    for key, value in block.state_dict().items():
        if key.rsplit(".", 1)[0] not in projected:
            state[key] = value.cpu().contiguous()

    metadata = {
        "samples": samples,
        "length": length,
        "chunk_rows": chunk_rows,
        "num_experts": len(experts),
        "top_k": cfg.num_experts_per_tok,
        "statistics": "all_tokens_mean_abs",
        "selection": "one_mid_bin_position_per_sequence",
        **common.report(),
        "attention": attention_counts,
        "experts": counts,
    }
    return state, metadata

