"""用小张量独立验证 GQA 分组、缓存位置和各后端的可见性规则。"""

import os

import pytest
import torch

from qdecode.attention import attention


def _inputs(heads=2, length=9, dim=8):
    generator = torch.Generator().manual_seed(247)

    def sample(n):
        # 刻意保留转置后的步长，模拟 Q/K/V 投影后的视图。
        t = torch.randn(2, length, n, dim, generator=generator, dtype=torch.float64)
        return t.transpose(1, 2)

    return sample(4), sample(heads), sample(heads)


def _oracle(q, k, v, bias, cap):
    """按头和时间位置分别切片，避免与待测实现共享掩码构造逻辑。"""
    batch, heads, length, dim = q.shape
    past = k.size(2) - length
    groups = heads // k.size(1)
    out = torch.zeros_like(q)
    for b in range(batch):
        for h in range(heads):
            for i in range(length):
                end = past + i + 1
                key = k[b, h // groups, :end]
                score = key @ q[b, h, i] / dim**0.5
                if cap is not None:
                    score = cap * torch.tanh(score / cap)
                score += bias[b, 0, i, :end]
                if torch.isfinite(score).any():
                    out[b, h, i] = score.softmax(-1) @ v[b, h // groups, :end]
    return out


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("backend", ["torch", "sdpa", "auto"])
def test_complete_and_cached_blocks_match(kv_heads, backend):
    q, k, v = _inputs(heads=kv_heads)
    full = attention(q, k, v, backend=backend)
    pieces = []
    start = 0
    # 首块、追加一块、连续两个单 token，涵盖三种因果掩码路径。
    for end in (3, 7, 8, 9):
        pieces.append(
            attention(
                q[:, :, start:end], k[:, :, :end], v[:, :, :end], backend=backend
            )
        )
        start = end
    torch.testing.assert_close(torch.cat(pieces, dim=2), full, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("backend,cap", [("torch", None), ("sdpa", None), ("auto", 0.6)])
def test_additive_mask_and_reference(backend, cap):
    q, k, v = _inputs()
    q = q[:, :, -4:]
    bias = torch.zeros(2, 1, 4, 9, dtype=q.dtype)
    bias[0, 0, 0, :6] = -torch.inf  # 可见前缀全被屏蔽，未屏蔽的未来键也不能访问。
    bias[1, 0, :, 2] = 1.75
    bias[1, 0, 2, 1] = -torch.inf
    target = _oracle(q, k, v, bias, cap)
    result = attention(q, k, v, backend=backend, softcap=cap, mask=bias)
    torch.testing.assert_close(result, target, rtol=1e-10, atol=1e-10)
    assert torch.equal(result[0, :, 0], torch.zeros_like(result[0, :, 0]))


@pytest.mark.parametrize("backend", ["torch", "sdpa"])
def test_decode_key_mask_and_empty_row(backend):
    q, k, v = _inputs()
    q = q[:, :, -1:]
    visible = torch.arange(9) == 7
    out = attention(q, k, v, mask=visible, backend=backend)
    torch.testing.assert_close(out, v[:, :, 7:8].repeat_interleave(2, dim=1))
    hidden = attention(q, k, v, mask=~torch.ones_like(visible), backend=backend)
    assert torch.equal(hidden, torch.zeros_like(q))


def test_softcap_cannot_reopen_masked_keys():
    # 如果先加 -inf 再做 tanh，第二个值会以非零概率泄漏到结果中。
    q = torch.ones(1, 1, 2, 1)
    k = torch.ones_like(q)
    v = torch.tensor([[[[3.0], [1e6]]]])
    mask = torch.tensor([[True, True], [True, False]])
    result = attention(q, k, v, mask=mask, softcap=0.25)
    torch.testing.assert_close(result, torch.full_like(q, 3.0))


def test_masked_rows_do_not_produce_nan_gradients():
    q, k, v = (x.requires_grad_() for x in _inputs())
    mask = torch.ones(2, 1, 9, 9, dtype=torch.bool)
    mask[:, :, 3] = False
    out = attention(q, k, v, backend="torch", softcap=1.0, mask=mask)
    out.square().sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))


def test_invalid_inputs_are_rejected():
    q, k, v = _inputs()
    with pytest.raises(ValueError, match="Hq"):
        attention(q[:, :3], k, v)
    with pytest.raises(ValueError, match="Tq"):
        attention(q, k[:, :, :-1], v[:, :, :-1])
    with pytest.raises(TypeError):
        attention(q.float(), k, v)
    with pytest.raises(TypeError):
        attention(q, k, v, mask=torch.ones(9, dtype=torch.int32))
    with pytest.raises(ValueError, match="广播"):
        attention(q, k, v, mask=torch.ones(2, 4, 9, 10))
    with pytest.raises(ValueError, match="softcap"):
        attention(q, k, v, softcap=float("nan"))
    with pytest.raises(ValueError, match="SDPA"):
        attention(q, k, v, backend="sdpa", softcap=0.2)
    with pytest.raises(ValueError, match="FlashAttention"):
        attention(q, k, v, backend="flash", mask=torch.ones(9))
    with pytest.raises(ValueError, match="未知"):
        attention(q, k, v, backend="bad")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.parametrize("backend", ["sdpa", "flash2", "flash4"])
def test_gpu_prefill_chunk_and_decode(backend):
    if backend.startswith("flash") and os.getenv("QDECODE_TEST_FLASH") != backend:
        pytest.skip(f"设置 QDECODE_TEST_FLASH={backend} 后验证指定的外部实现")
    host = _inputs(length=65, dim=64)
    q, k, v = (x.to("cuda", dtype=torch.float16) for x in host)
    # 由双精度完整前向产生基准，避免在同一 GPU 上重复调用待测内核。
    expected = attention(*host, backend="torch")
    for start in (0, 57, 64):
        result = attention(q[:, :, start:], k, v, backend=backend)
        torch.testing.assert_close(
            result.cpu().double(), expected[:, :, start:], rtol=4e-3, atol=4e-3
        )
