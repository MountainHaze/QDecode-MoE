"""独立核对路由与本地贡献。小张量走 CPU，30B 结构只构造一层 meta 权重。"""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qdecode.config import ModelConfig
from qdecode.model import Block, Decoder, KVCache, SelfAttention, rope_table
from qdecode.moe import SparseMoE
from qdecode.parallel import Parallel


@pytest.fixture(autouse=True)
def _fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        yield


@pytest.fixture
def cfg():
    # 注意力投影宽度 4 × 8 = 32，与残差通道数 24 不同。
    return ModelConfig(
        vocab_size=57, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        model_type="qwen3_moe", num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=16, norm_topk_prob=True,
    )


@pytest.mark.parametrize("layout,first,count,width", [("tp", 0, 128, 384), ("ep", 64, 64, 768)])
def test_coder_30b_layer_shapes(cfg, layout, first, count, width):
    # 单层规格来自 https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json
    cfg = replace(
        cfg, hidden_size=2048, intermediate_size=6144, num_attention_heads=32,
        num_key_value_heads=4, head_dim=128, num_experts=128, num_experts_per_tok=8,
        moe_intermediate_size=768, rope_theta=10_000_000.0,
    )
    with torch.device("meta"):
        layer = Block(cfg, Parallel(rank=1, size=2), expert_layout=layout)
    assert list(layer.mlp.experts) == [str(i) for i in range(first, first + count)]
    state = layer.state_dict()
    assert all(t.is_meta for t in state.values())
    assert not any(name.endswith(".bias") for name in state)
    assert state["self_attn.q_proj.weight"].shape == (2048, 2048)
    assert state["self_attn.k_proj.weight"].shape == (256, 2048)
    assert state["self_attn.v_proj.weight"].shape == (256, 2048)
    assert state["self_attn.o_proj.weight"].shape == (2048, 2048)
    assert state["self_attn.q_norm.weight"].shape == (128,)
    assert state["self_attn.k_norm.weight"].shape == (128,)
    assert state["mlp.gate.weight"].shape == (128, 2048)
    prefix = f"mlp.experts.{first}."
    assert state[prefix + "gate_proj.weight"].shape == (width, 2048)
    assert state[prefix + "up_proj.weight"].shape == (width, 2048)
    assert state[prefix + "down_proj.weight"].shape == (2048, width)


@torch.no_grad()
def test_head_norm_precedes_rope(cfg):
    layer = SelfAttention(cfg, Parallel())
    h = torch.randn(2, 3, cfg.hidden_size)
    cos, sin = rope_table(cfg, 3, 3, h.device, h.dtype)
    # 非常量权重使“先旋转后归一化”的实现也会被此对照捕捉。
    layer.q_norm.weight.copy_(torch.linspace(0.25, 1.5, cfg.head_dim))
    layer.k_norm.weight.copy_(torch.linspace(1.2, 0.3, cfg.head_dim))

    def expected(proj, norm):
        heads = proj(h).reshape(2, 3, -1, cfg.head_dim).transpose(1, 2)
        n = F.rms_norm(heads, (cfg.head_dim,), norm.weight, eps=cfg.rms_norm_eps)
        a, b = n.chunk(2, dim=-1)
        return n * cos.repeat(1, 2) + torch.cat((-b, a), -1) * sin.repeat(1, 2)

    with patch("qdecode.model.attention", side_effect=lambda q, k, v, **kw: q) as attn:
        layer(h, (cos, sin), 0, None, "torch", None)
    q, k, v = attn.call_args.args
    torch.testing.assert_close(q, expected(layer.q_proj, layer.q_norm))
    torch.testing.assert_close(k, expected(layer.k_proj, layer.k_norm))
    torch.testing.assert_close(v, layer.v_proj(h).reshape(2, 3, 2, 8).transpose(1, 2))


@pytest.mark.parametrize("normalize", [True, False])
@torch.no_grad()
def test_dispatch_matches_dense_weighted_experts(cfg, normalize):
    layer = SparseMoE(replace(cfg, norm_topk_prob=normalize))
    x = torch.randn(2, 5, cfg.hidden_size)
    flat = x.flatten(0, 1)
    prob = (flat @ layer.gate.weight.T).softmax(-1)
    keep = prob.argsort(descending=True)[:, :cfg.num_experts_per_tok]
    chosen = prob.gather(1, keep)
    if normalize:
        chosen = chosen / chosen.sum(-1, keepdim=True)
    weights, experts = layer.route(flat)
    assert weights.dtype == torch.float32
    assert torch.equal(experts, keep)
    torch.testing.assert_close(weights, chosen)

    # 对照路径让每个专家处理所有 token，再以零权重屏蔽未命中的结果。
    coeff = torch.zeros_like(prob).scatter_(1, keep, chosen)
    outputs = torch.stack([expert(flat) for expert in layer.experts.values()], dim=1)
    expected = (outputs * coeff[..., None]).sum(1).view_as(x)
    torch.testing.assert_close(layer(x), expected)


@pytest.mark.parametrize("layout", ["tp", "ep"])
@torch.no_grad()
def test_local_expert_contributions_sum_to_full(cfg, layout):
    full = SparseMoE(cfg)
    x = torch.randn(2, 3, cfg.hidden_size)
    contributions = []
    for rank in range(2):
        tp = Parallel(rank=rank, size=2)
        local = SparseMoE(cfg, tp, expert_layout=layout)
        local.gate.load_state_dict(full.gate.state_dict())
        for key, expert in local.experts.items():
            state = full.experts[key].state_dict()
            if layout == "tp":
                state = {
                    name: tp.slice(t, 1 if name == "down_proj.weight" else 0)
                    for name, t in state.items()
                }
            expert.load_state_dict(state)
        # 拦截集合通信，只收集局部结果，在当前进程执行最后的求和。
        with patch("qdecode.parallel.dist.all_reduce") as reduce:
            contributions.append(local(x))
            reduce.assert_called_once()
    torch.testing.assert_close(contributions[0] + contributions[1], full(x))


@torch.no_grad()
def test_empty_ep_rank_still_participates(cfg):
    layer = SparseMoE(cfg, Parallel(rank=1, size=2), "ep")
    layer.gate.weight.zero_()
    layer.gate.weight[:2, 0] = 10.0
    # 所有 token 都只命中编号 0、1，当前 rank 仅持有 2、3。
    with patch("qdecode.parallel.dist.all_reduce") as reduce:
        result = layer(torch.ones(2, 3, cfg.hidden_size))
        reduce.assert_called_once()
    assert torch.equal(result, torch.zeros_like(result))


@torch.no_grad()
def test_moe_decoder_cache_and_causality(cfg):
    model = Decoder(cfg, backend="torch").eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 7))
    full = model(ids, last_only=False)
    cache = KVCache(capacity=ids.size(1))
    pieces = [model(block, cache, last_only=False) for block in ids.split([3, 3, 1], 1)]
    assert cache.position == ids.size(1)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=2e-5, rtol=2e-5)
