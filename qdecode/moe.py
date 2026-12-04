"""Qwen3-MoE 的稀疏前馈层。输入在各 rank 上已复制，专家只产生局部贡献。"""

import torch
from torch import nn
from torch.nn import functional as F

from .parallel import Parallel


class Expert(nn.Module):
    """输入为 [分派给当前专家的 token 数, 隐藏宽度]，内部无集合通信。"""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoE(nn.Module):
    """TP 切分每个专家的中间维度，EP 按全局专家编号分片。"""

    def __init__(self, cfg, tp=Parallel(), expert_layout="tp"):
        super().__init__()
        self.tp = tp
        self.expert_layout = expert_layout
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("每个 token 的路由数量须在 1 与专家总数之间")
        if expert_layout == "tp":
            self.first, self.last = 0, self.num_experts
            lo, hi = tp.bounds(cfg.moe_intermediate_size)
            width = hi - lo
        elif expert_layout == "ep":
            self.first, self.last = tp.bounds(self.num_experts)
            width = cfg.moe_intermediate_size
        else:
            raise ValueError("expert_layout 只能是 tp 或 ep")
        self.gate = nn.Linear(cfg.hidden_size, self.num_experts, bias=False)
        # 模块名保留全局编号，加载权重和逐专家校准时可直接定位。
        self.experts = nn.ModuleDict({
            str(i): Expert(cfg.hidden_size, width) for i in range(self.first, self.last)
        })

    def route(self, flat):
        """在完整专家集合上选取 top-k，返回 FP32 概率与全局专家编号。"""
        probs = F.softmax(self.gate(flat), dim=-1, dtype=torch.float32)
        weights, indices = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, indices

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        weights, indices = self.route(flat)
        # 展平后的第 p 个路由槽属于第 p // top_k 个 token。
        # 仅排序槽号，避免构造 [tokens, top_k, hidden] 的完整输入副本。
        sorted_ids, slots = indices.flatten().sort(stable=True)
        edges = torch.arange(self.first, self.last + 1, device=x.device)
        # 一次取回本地专家边界，避免每位专家单独从 GPU 读回计数。
        bounds = torch.searchsorted(sorted_ids, edges).tolist()
        rows = slots // self.top_k
        coeff = weights.flatten().index_select(0, slots)
        combined = torch.zeros_like(flat, dtype=torch.float32)
        for i, (start, end) in enumerate(zip(bounds, bounds[1:]), self.first):
            if start == end:
                continue
            token_ids = rows[start:end]
            local = self.experts[str(i)](flat.index_select(0, token_ids))
            combined.index_add_(0, token_ids, local.float() * coeff[start:end, None])
        # EP 下没有命中本地专家的 rank 也要参加归约。输入已复制，无需交换 token。
        return self.tp.sum(combined).to(x.dtype).view_as(x)
