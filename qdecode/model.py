"""Qwen2 与 Qwen3-MoE 的推理图。KV 缓存属于单次请求。"""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .attention import attention
from .moe import SparseMoE
from .parallel import Parallel


@dataclass
class KVCache:
    capacity: int
    position: int = 0
    data: dict = field(default_factory=dict)

    def append(self, layer, k, v):
        # 一次分配，后续仅写入新 token，避免逐步 cat 导致累积拷贝。
        if not 0 <= self.position <= self.capacity:
            raise ValueError("无效的缓存起点")
        if k.ndim != 4 or k.shape != v.shape or k.device != v.device or k.dtype != v.dtype:
            raise ValueError("K 和 V 必须是形状、设备和类型均相同的四维张量")
        end = self.position + k.shape[2]
        if end > self.capacity:
            raise ValueError("KV 缓存空间不足")
        if layer not in self.data:
            if self.position:
                raise RuntimeError("缺失前缀缓存")
            shape = (*k.shape[:2], self.capacity, k.shape[-1])
            self.data[layer] = (k.new_empty(shape), v.new_empty(shape))
        kc, vc = self.data[layer]
        if kc.shape != (*k.shape[:2], self.capacity, k.shape[-1]) or kc.device != k.device or kc.dtype != k.dtype:
            raise ValueError("一次请求不能切换批量、设备或数据类型")
        kc[:, :, self.position:end].copy_(k)
        vc[:, :, self.position:end].copy_(v)
        return kc[:, :, :end], vc[:, :, :end]


def rope_table(cfg, start, length, device, dtype):
    # 频率和绝对位置始终用 float32，避免长上下文下相邻位置舍入为同值。
    index = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device)
    freq = cfg.rope_theta ** (-index / cfg.head_dim)
    pos = torch.arange(start, start + length, dtype=torch.float32, device=device)
    angle = torch.outer(pos, freq)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, table):
    cos, sin = table
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, cfg, width=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.hidden_size if width is None else width))
        self.eps = cfg.rms_norm_eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class SelfAttention(nn.Module):
    def __init__(self, cfg, tp):
        super().__init__()
        self.tp = tp
        self.dim = cfg.head_dim
        self.q_heads = cfg.num_attention_heads // tp.size
        self.kv_heads = cfg.num_key_value_heads // tp.size
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.q_heads * self.dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(h, self.kv_heads * self.dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(h, self.kv_heads * self.dim, bias=cfg.attention_bias)
        self.qkv_graph = None
        self.o_proj = nn.Linear(self.q_heads * self.dim, h, bias=False)
        # Qwen3-MoE 每个头单独求均方根，缩放参数在同类头间共享。
        self.q_norm = RMSNorm(cfg, self.dim) if cfg.is_moe else nn.Identity()
        self.k_norm = RMSNorm(cfg, self.dim) if cfg.is_moe else nn.Identity()

    def forward(self, hidden, table, layer, cache, backend, softcap):
        batch, length, _ = hidden.shape

        def heads(t, n):
            return t.view(batch, length, n, self.dim).transpose(1, 2)

        if self.qkv_graph is not None and batch == 1 and length == 1:
            q, k, v = self.qkv_graph(hidden, layers=(self.q_proj, self.k_proj, self.v_proj))
        else:
            q, k, v = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
        q = rotate(self.q_norm(heads(q, self.q_heads)), table)
        k = rotate(self.k_norm(heads(k, self.kv_heads)), table)
        v = heads(v, self.kv_heads)
        if cache is not None:
            k, v = cache.append(layer, k, v)
        y = attention(q, k, v, backend=backend, softcap=softcap)
        y = y.transpose(1, 2).reshape(batch, length, -1)
        return self.tp.sum(self.o_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg, tp):
        super().__init__()
        self.tp = tp
        h, f = cfg.hidden_size, cfg.intermediate_size // tp.size
        self.gate_proj = nn.Linear(h, f, bias=False)
        self.up_proj = nn.Linear(h, f, bias=False)
        self.down_proj = nn.Linear(f, h, bias=False)

    def forward(self, x):
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.tp.sum(self.down_proj(gated))


class Block(nn.Module):
    def __init__(self, cfg, tp=Parallel(), expert_layout="tp"):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg)
        self.self_attn = SelfAttention(cfg, tp)
        self.post_attention_layernorm = RMSNorm(cfg)
        self.mlp = SparseMoE(cfg, tp, expert_layout) if cfg.is_moe else MLP(cfg, tp)

    def forward(self, x, table, layer=0, cache=None, backend="auto", softcap=None):
        x = x + self.self_attn(self.input_layernorm(x), table, layer, cache, backend, softcap)
        return x + self.mlp(self.post_attention_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, cfg, tp=Parallel(), backend="auto", softcap=None, expert_layout="tp"):
        super().__init__()
        cfg.check(tp.size, expert_layout)
        self.cfg, self.tp, self.backend, self.softcap = cfg, tp, backend, softcap
        self.expert_layout = expert_layout
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, tp, expert_layout) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, ids, cache=None, *, last_only=True):
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("输入需为非空的 [batch, tokens]")
        start = cache.position if cache is not None else 0
        if start + ids.size(1) > self.cfg.max_position_embeddings:
            raise ValueError("上下文超过模型支持的最大长度")
        hidden = self.embed_tokens(ids)
        table = rope_table(self.cfg, start, ids.size(1), hidden.device, hidden.dtype)
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, table, i, cache, self.backend, self.softcap)
        # 所有层写入成功才推进请求游标。
        if cache is not None:
            cache.position += ids.size(1)
        if last_only:
            hidden = hidden[:, -1:, :]
        return self.lm_head(self.norm(hidden)).float()
