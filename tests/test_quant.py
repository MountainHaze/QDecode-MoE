"""固定权重和校准样本的对照测试。默认不触发 C++ 扩展编译。"""

import os

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from qdecode.quant import W4Linear, linear_from_state_dict, quantize_linear


def _linear(k: int, n: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(k, n, bias=bias)
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(n, k, generator=gen) / k**0.5)
        if bias:
            layer.bias.copy_(torch.linspace(-0.1, 0.1, n))
    return layer


def test_nibble_order_and_tail():
    layer = nn.Linear(17, 1, bias=False)
    w = torch.tensor([list(range(16)) + [9]], dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(w)
    q = quantize_linear(layer, "w4a16", group_size=16)
    assert q.packed.tolist() == [[0x76543210, 0xFEDCBA98 - 2**32, 0xF]]
    torch.testing.assert_close(q.dequantize(), w)


@pytest.mark.parametrize("group_size", [1, 3, 8, 128])
def test_constant_groups_and_zero_inputs(group_size):
    layer = _linear(13, 3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.0, -1.5, 3.0])[:, None].expand(3, 13))
    q = quantize_linear(layer, "w4a16", calibration=torch.zeros(2, 13), group_size=group_size)
    assert torch.equal(q.input_scale, torch.ones(13))
    torch.testing.assert_close(q.dequantize(), layer.weight)
    torch.testing.assert_close(q(torch.zeros(13)), layer.bias)
    assert q(torch.zeros(2, 0, 13)).shape == (2, 0, 3)


@pytest.mark.parametrize("k, group_size", [(35, 5), (896, 128), (893, 128)])
def test_w4_non_contiguous_input(k, group_size):
    layer = _linear(k, 13)
    x = torch.linspace(-0.5, 0.5, 6 * k).reshape(2, k, 3).transpose(1, 2)
    q = quantize_linear(layer, "w4a16", group_size=group_size)
    assert isinstance(q, W4Linear)
    assert q.packed.shape == (13, (k + 7) // 8)
    assert q.scales.shape == (13, 7)
    assert q.zeros.dtype == torch.uint8
    expected = F.linear(x / q.input_scale, q.dequantize(), layer.bias)
    torch.testing.assert_close(q(x), expected)


def test_awq_search_keeps_identity_as_candidate():
    layer = _linear(64, 12)
    x = torch.randn(2, 11, 64, generator=torch.Generator().manual_seed(13))
    x[..., ::7] *= 25
    base = quantize_linear(layer, "w4a16", group_size=16)
    tuned = quantize_linear(layer, "w4a16", calibration=x, group_size=16)
    expected = layer(x)
    assert F.mse_loss(tuned(x), expected) <= F.mse_loss(base(x), expected) + 1e-6
    torch.testing.assert_close(
        tuned(x), F.linear(x / tuned.input_scale, tuned.dequantize(), layer.bias)
    )


def test_smoothquant_per_channel_rescale():
    layer = _linear(3, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[4.0, 2, 0], [1.0, 2, 0]]))
    x = torch.tensor([[100.0, -1, 10], [0.0, 0, 0]])
    q = quantize_linear(layer, "w8a8", calibration=x)
    assert q.qweight.dtype == torch.int8 and q.scales.shape == (2,)
    torch.testing.assert_close(q.input_scale, torch.tensor([5.0, 0.5**0.5, 1.0]))
    torch.testing.assert_close(q(x), layer(x), rtol=0.03, atol=1e-6)


@pytest.mark.parametrize("mode", ["w4a16", "w8a8", "fp8"])
@pytest.mark.parametrize("bias", [True, False])
def test_checkpoint_round_trip(mode, bias):
    if mode == "fp8" and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("需要支持 E4M3 存储的 PyTorch")
    x = torch.linspace(-2, 2, 5 * 19).reshape(5, 19)
    original = _linear(19, 8, bias)
    q = quantize_linear(original, mode, calibration=x, group_size=7)
    if mode == "fp8":
        assert q.qweight.dtype == torch.float8_e4m3fn
    state = {key: value.clone() for key, value in q.state_dict().items()}
    assert ("bias" in state) == bias
    loaded = linear_from_state_dict(state, mode, group_size=7)
    assert not list(loaded.parameters())
    torch.testing.assert_close(loaded(x), q(x), rtol=0, atol=0)
    assert torch.isfinite(loaded(x)).all()


def test_bad_shape_or_group_is_rejected():
    layer = _linear(9, 4)
    with pytest.raises(ValueError, match="group_size"):
        quantize_linear(layer, "w4a16", group_size=0)
    with pytest.raises(ValueError, match="校准"):
        quantize_linear(layer, "w8a8", calibration=torch.zeros(5, 8))
    q = quantize_linear(layer, "w4a16", group_size=8)
    with pytest.raises(ValueError, match="分组"):
        linear_from_state_dict(q.state_dict(), "w4a16", group_size=128)


@pytest.mark.skipif(
    os.getenv("QDECODE_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="需主动启用 CUDA 编译测试",
)
@torch.inference_mode()
def test_calibrated_cuda_gemv_matches_torch():
    layer = _linear(896, 17).cuda().half()
    x = torch.linspace(-0.4, 0.4, 2 * 896, device="cuda").half().view(1, 2, 896)
    q = quantize_linear(layer, "w4a16", calibration=x, group_size=128, use_cuda_kernel=True)
    native = q(x)
    q.use_cuda_kernel = False
    torch.testing.assert_close(native, q(x), rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_column_chunks_share_activation_scale(dtype):
    from qdecode.quant import _encode_rows

    x = torch.tensor([[1.0, -0.5, 123.0, 2.0], [-13.0, 0.5, 0.0, 0.0]])
    full, scales = _encode_rows(x, dtype, torch.float32)

    class SimulatedRanks:
        def maximum(self, local):
            return x.abs().amax(1)

    for i, chunk in enumerate(x.chunk(2, dim=1)):
        codes, local_scales = _encode_rows(chunk, dtype, torch.float32, tp=SimulatedRanks())
        torch.testing.assert_close(scales, local_scales)
        torch.testing.assert_close(codes.float(), full[:, i * 2:i * 2 + 2].float())
