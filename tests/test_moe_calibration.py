"""用微型 Qwen3-MoE 对照实际前向、全专家覆盖以及分块尾部。"""

import json

import pytest
import torch
from torch.nn import functional as F

import qdecode.moe_calibration as calibration
from qdecode.config import ModelConfig
from qdecode.model import Block, rope_table
from qdecode.quant import linear_from_state_dict


def _fixture():
    # O 的输入宽度为 12，隐藏宽度为 8，可以发现误用归一化输入的实现。
    cfg = ModelConfig(
        model_type="qwen3_moe",
        vocab_size=20,
        hidden_size=8,
        num_hidden_layers=1,
        intermediate_size=12,
        head_dim=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        moe_intermediate_size=10,
        num_experts=3,
        num_experts_per_tok=1,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(39)
        block = Block(cfg).to(torch.bfloat16).eval()
        # 所有输入保持正值，使普通前向只命中专家 0。
        block.self_attn.o_proj.weight.zero_()
        block.mlp.gate.weight.fill_(-1)
        block.mlp.gate.weight[0].fill_(1)
        hidden = (torch.rand(3, 5, 8) + 0.25).bfloat16()
    return block, hidden, cfg


@pytest.mark.parametrize("chunk", [1, 31, 256, 4096])
def test_representative_positions_cover_every_sample(chunk):
    n, length = 259, 7
    x = torch.arange(n * length * 3, dtype=torch.float32).view(n * length, 3)
    stats = calibration._Coverage(n, length, 3, "cpu", x.dtype)
    for rows in x.split(chunk):
        stats.add(rows)
    torch.testing.assert_close(stats.mean_abs(), x.abs().mean(0))
    assert stats.seen == n * length and stats.selected == n
    assert [index // length for index in stats.targets] == list(range(n))
    torch.testing.assert_close(stats.probes, x[stats.targets], rtol=0, atol=0)


@torch.no_grad()
def test_cold_experts_use_real_activations_and_preserve_routed_output(monkeypatch):
    block, hidden, cfg = _fixture()
    original = hidden.clone()
    table = rope_table(cfg, 0, 5, "cpu", hidden.dtype)
    o_inputs = []

    def record_o(_module, args):
        o_inputs.append(args[0].clone())

    handle = block.self_attn.o_proj.register_forward_pre_hook(record_o)
    try:
        expected = torch.cat([block(b, table, backend="torch") for b in hidden.split(2)])
    finally:
        handle.remove()

    common = block.post_attention_layernorm(original).flatten(0, 1)
    _, routed = block.mlp.route(common)
    assert (routed == 0).all()

    # 检查真正传给缩放搜索的统计量，而非仅检查报告里的计数。
    inputs = {}
    original_quantizer = calibration.quantize_w4_with_stats

    def collect(linear, mean_abs, probes, **kwargs):
        inputs[linear] = (mean_abs.clone(), probes.clone())
        return original_quantizer(linear, mean_abs, probes, **kwargs)

    monkeypatch.setattr(calibration, "quantize_w4_with_stats", collect)
    state, info = calibration.quantize_moe_layer(
        block, hidden, cfg, "cpu", group_size=4, batch_size=2, backend="torch", chunk_rows=4
    )
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)
    assert json.loads(json.dumps(info)) == info
    assert len(inputs) == 4 + 3 * cfg.num_experts
    assert info["statistics_rows"] == 15 and info["search_rows"] == 3

    def check(linear, x):
        mean, probes = inputs[linear]
        torch.testing.assert_close(mean, x.float().abs().mean(0))
        # 三条长度为 5 的序列，各取相对位置 0、2、4。
        torch.testing.assert_close(probes, x[[0, 7, 14]])

    for name in ("q_proj", "k_proj", "v_proj"):
        check(getattr(block.self_attn, name), block.input_layernorm(original).flatten(0, 1))
    check(block.self_attn.o_proj, torch.cat(o_inputs).flatten(0, 1))

    for key, expert in block.mlp.experts.items():
        check(expert.gate_proj, common)
        check(expert.up_proj, common)
        gated = F.silu(expert.gate_proj(common)) * expert.up_proj(common)
        check(expert.down_proj, gated)
        assert info["experts"][key] == {
            "statistics_rows": 15, "search_rows": 3,
            "down_statistics_rows": 15, "down_search_rows": 3,
        }

    for name in (
        "mlp.gate.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
        "input_layernorm.weight", "post_attention_layernorm.weight",
    ):
        assert state[name].dtype == torch.bfloat16
        torch.testing.assert_close(state[name], block.state_dict()[name])
    assert all(t.device.type == "cpu" and t.is_contiguous() for t in state.values())
    for name, module in block.named_modules():
        if module not in inputs:
            continue
        prefix = name + "."
        tensors = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        assert set(tensors) == {"packed", "scales", "zeros", "input_scale"}
        restored = linear_from_state_dict(tensors, "w4a16", group_size=4)
        assert restored.input_scale.dtype == restored.scales.dtype == torch.bfloat16
        assert restored.in_features == module.in_features
        assert restored.out_features == module.out_features


def test_missing_global_expert_is_rejected_before_hidden_changes():
    block, hidden, cfg = _fixture()
    del block.mlp.experts["1"]
    before = hidden.clone()
    with pytest.raises(ValueError, match="全部专家"):
        calibration.quantize_moe_layer(
            block, hidden, cfg, "cpu", group_size=4, batch_size=1, backend="torch"
        )
    assert torch.equal(hidden, before)


def test_failed_forward_removes_calibration_hooks(monkeypatch):
    block, hidden, cfg = _fixture()

    def fail(*args, **kwargs):
        raise RuntimeError("中断前向")

    monkeypatch.setattr(block.self_attn, "forward", fail)
    with pytest.raises(RuntimeError, match="中断前向"):
        calibration.quantize_moe_layer(
            block, hidden, cfg, "cpu", group_size=4, batch_size=1, backend="torch"
        )
    for module in (block.self_attn.q_proj, block.self_attn.o_proj, block.mlp):
        assert not module._forward_pre_hooks

