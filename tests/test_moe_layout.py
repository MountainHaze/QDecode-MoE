"""纯 CPU 的权重布局与聚合检查。不创建进程组，不需要下载权重。"""

from dataclasses import replace

import pytest
import torch

from qdecode.moe import SparseMoE
from qdecode.parallel import Parallel
from qdecode.quant import _pack
from scripts.check_moe import (
    FIELDS, fixture, fixture_config, install, make_projection, partition,
    reconstruct, reference, unpack,
)


class LocalParallel(Parallel):
    """将归约留给测试函数，保留单个逻辑 rank 的局部贡献供断言。"""

    def sum(self, partial):
        return partial


def test_known_int4_words():
    codes = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7] + [15] * 8 + [10, 11]], dtype=torch.uint8)
    packed = _pack(codes)
    assert packed.dtype == torch.int32
    assert packed.tolist() == [[0x76543210, -1, 0xBA]]
    assert torch.equal(unpack(packed, 18), codes)


@pytest.mark.parametrize("layout", ["tp", "ep"])
@pytest.mark.parametrize("proj", ["gate_proj", "up_proj", "down_proj"])
def test_rebuild_exact_quantized_parameters(layout, proj):
    rng = torch.Generator().manual_seed(1729)
    n, k = (8, 768) if proj == "down_proj" else (768, 8)
    raw, state = make_projection(4, n, k, rng, torch.bfloat16)
    parts = [partition(state, LocalParallel(rank, 2), layout, proj) for rank in range(2)]
    if proj == "down_proj":
        width = 384 if layout == "tp" else 768
        assert parts[0]["input_scale"].size(-1) == width
        assert parts[0]["packed"].size(-1) == width // 8
        assert parts[0]["zeros"].size(-1) == width // 128
    for key in FIELDS:
        full = reconstruct([part[key] for part in parts], layout, proj, key)
        assert torch.equal(full, state[key])
        if key == "packed":
            assert torch.equal(unpack(full, k), raw)


def test_unaligned_down_must_fail_before_slicing():
    # 640 能被 2 整除，但 320 不是 128 的整数倍。
    state = {"input_scale": torch.ones(4, 640)}
    with pytest.raises(ValueError, match="量化组"):
        partition(state, LocalParallel(0, 2), "tp", "down_proj")


def test_replicated_scale_mismatch():
    with pytest.raises(ValueError, match="不一致"):
        reconstruct([torch.ones(1), torch.zeros(1)], "tp", "gate_proj", "input_scale")


@pytest.mark.parametrize("layout", ["tp", "ep"])
@torch.no_grad()
def test_two_local_contributions_match_dense_oracle(layout):
    # 缩小输入宽度和权重体积，保持专家宽度、路由次数、打包及分组边界不变。
    cfg = replace(fixture_config(), hidden_size=8, head_dim=2)
    cfg.check(2, layout)
    x, gate, bank, weights, ids = fixture(cfg, torch.float32)
    expected = reference(x, bank, weights, ids)
    partials = []
    for rank in (0, 1):
        tp = LocalParallel(rank, 2)
        model = SparseMoE(cfg, tp, expert_layout=layout)
        model.gate.weight.copy_(gate)
        install(model, bank, tp, layout, "cpu", False)
        p, idx = model.route(x)
        assert idx.shape == (len(x), 8) and torch.equal(idx, ids)
        torch.testing.assert_close(p, weights)
        torch.testing.assert_close(p.sum(dim=1), torch.ones(len(x)))
        partials.append(model(x[None])[0])
    if layout == "ep":
        assert partials[0][0].count_nonzero().item() == 0
        assert partials[1][0].count_nonzero().item() > 0
    torch.testing.assert_close(partials[0] + partials[1], expected, atol=1e-5, rtol=3e-5)
