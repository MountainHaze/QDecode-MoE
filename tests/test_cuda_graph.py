"""固定投影的输入契约可以在 CPU 上验证，实际捕获需显式开启 CUDA 用例。"""

import os

import pytest
import torch
from torch import nn

from qdecode.cuda_graph import W4ProjectionGraph
from qdecode.quant import quantize_linear


def _layer(k=17, device="cpu", dtype=torch.float32):
    dense = nn.Linear(k, 33, bias=True, device=device, dtype=dtype)
    return quantize_linear(dense, "w4a16", use_cuda_kernel=True)


def test_eager_and_input_contract():
    layer = _layer()
    x = torch.randn(2, 3, 17)
    graph = W4ProjectionGraph(layer, x, enabled=False)
    assert not graph.captured
    y = torch.randn(2, 3, 34)[..., ::2]
    torch.testing.assert_close(graph(y), layer(y))
    with pytest.raises(ValueError, match="形状"):
        graph(x.reshape(6, 17))
    with pytest.raises(ValueError, match="类型"):
        graph(x.double())
    with pytest.raises(ValueError, match="梯度"):
        graph(x.requires_grad_())


def test_capture_rejects_invalid_arguments():
    layer = _layer()
    x = torch.randn(1, 17)
    with pytest.raises(TypeError, match="W4Linear"):
        W4ProjectionGraph(nn.Linear(17, 33), x)
    with pytest.raises(ValueError, match="warmup"):
        W4ProjectionGraph(layer, x, warmup=0)
    with pytest.raises(ValueError, match="非空"):
        W4ProjectionGraph(layer, x[:0])
    with pytest.raises(ValueError, match="in_features"):
        W4ProjectionGraph(layer, x[:, :-1])
    with pytest.raises(ValueError, match="CUDA"):
        W4ProjectionGraph(layer, x)


cuda = pytest.mark.skipif(
    os.getenv("QDECODE_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="需显式开启 CUDA Graph 测试并安装 CUDA 工具链",
)


@cuda
@pytest.mark.parametrize("rows,k", [(1, 896), (8, 384), (9, 768), (32, 897)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graph_matches_eager_across_streams(rows, k, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("当前 GPU 不支持 BF16")
    layer = _layer(k, "cuda", dtype)
    example = torch.randn(rows, k, device="cuda", dtype=dtype)
    graph = W4ProjectionGraph(layer, example)
    assert graph.captured
    first = graph(example)
    expected = layer(example)
    # 交错使用两个调用流和非连续输入，验证重放能接收新值且不会覆盖旧结果。
    caller = torch.cuda.current_stream()
    other = torch.cuda.Stream()
    other.wait_stream(caller)
    with torch.cuda.stream(other):
        x = torch.randn(rows, k * 2, device="cuda", dtype=dtype)[:, ::2]
        second = graph(x)
        second_ref = layer(x)
    third = graph(torch.zeros_like(example))
    caller.wait_stream(other)
    assert torch.cuda.current_stream() == caller
    assert len({first.data_ptr(), second.data_ptr(), third.data_ptr()}) == 3
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, second_ref)
    torch.testing.assert_close(third, layer(torch.zeros_like(example)))
    with pytest.raises(ValueError, match="设备"):
        graph(example.cpu())


@cuda
def test_graph_refuses_stale_binding():
    layer = _layer(384, "cuda", torch.float16)
    x = torch.randn(1, 384, device="cuda", dtype=torch.float16)
    graph = W4ProjectionGraph(layer, x)
    layer.use_cuda_kernel = False
    with pytest.raises(RuntimeError, match="重新捕获"):
        graph(x)
    layer.use_cuda_kernel = True
    layer.scales = layer.scales.clone()
    with pytest.raises(RuntimeError, match="重新捕获"):
        graph(x)
