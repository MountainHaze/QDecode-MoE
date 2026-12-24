"""W4A16 Tensor Core 路径对照。设置 QDECODE_TEST_CUDA=1 启用硬件检查。"""

import os

import pytest
import torch

from qdecode.cuda_ext import gemm


cuda = pytest.mark.skipif(
    os.getenv("QDECODE_TEST_CUDA") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="需要显式启用 CUDA 测试且设备为 SM80 或更新架构",
)


def _case(m, n, k, group, offset, dtype, device):
    # 从原始码值构造参考值。不复用项目里的打包与反量化函数。
    rng = torch.Generator().manual_seed(2026 + k)
    words = (k + 7) // 8
    groups = (k + group - 1) // group
    x = (torch.randn(m * k + offset, generator=rng) * 0.12).to(dtype)
    codes = torch.randint(16, (n, words * 8), generator=rng, dtype=torch.int32)
    codes[:, k:] = 15  # 特意将尾字填满，未参与计算的补位不能污染结果。
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (codes.view(n, words, 8).long() << shifts).sum(-1).int()
    scales = (0.002 + torch.rand(n, groups, generator=rng) * 0.018).to(dtype)
    zeros = torch.randint(16, (n, groups), dtype=torch.uint8, generator=rng)
    g = torch.arange(k) // group
    weights = ((codes[:, :k].float() - zeros[:, g].float()) * scales[:, g].float()).to(dtype)
    # WMMA 的输入为半精度权重，乘加累积为 FP32，不能拿未舍入权重做逐位比较。
    ref = (x[offset:].view(m, k).float() @ weights.float().T).to(dtype)
    # 先搬到设备再切片，保证偏移量能覆盖连续但首地址未对齐的输入。
    dev_x = x.to(device)[offset:].view(m, k)
    return (dev_x, packed.to(device), scales.to(device), zeros.to(device), group), ref


def test_gemm_rejects_cpu_without_building():
    args, _ = _case(2, 3, 7, 4, 0, torch.float16, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        gemm(*args)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,k,group,offset",
    [
        (1, 1, 1, 128, 0),       # 最小输入
        (8, 19, 17, 7, 0),      # 同一压缩字跨组
        (9, 33, 888, 128, 0),   # 进入 GEMM 的典型边界，向量路径最后一块只有 24 列
        (16, 32, 896, 128, 0),  # 七个完整量化组
        (17, 63, 897, 128, 0),  # 第八组仅一个码
        (31, 35, 384, 128, 1),  # MoE TP 本地宽度，激活地址错位
        (32, 64, 768, 128, 0),  # MoE EP 完整宽度
        (33, 67, 65, 64, 0),    # M、N、K 同时落入尾块
        (64, 65, 5120, 128, 0), # 32B 稠密模型的隐藏宽度
    ],
)
@torch.inference_mode()
def test_gemm_tiles(m, n, k, group, offset, dtype):
    args, ref = _case(m, n, k, group, offset, dtype, "cuda")
    if offset:
        assert args[0].data_ptr() % 16 != 0
    actual = gemm(*args)
    assert actual.shape == (m, n) and actual.dtype == dtype
    atol, rtol = (0.001, 0.002) if dtype == torch.float16 else (0.002, 0.01)
    torch.testing.assert_close(actual.cpu(), ref, atol=atol, rtol=rtol)


@cuda
def test_gemm_boundaries_and_invalid_storage():
    (x, p, s, z, g), _ = _case(17, 32, 896, 128, 0, torch.float16, "cuda")
    assert gemm(x[:0], p, s, z, g).shape == (0, len(p))
    assert gemm(x, p[:0], s[:0], z[:0], g).shape == (len(x), 0)
    with pytest.raises(RuntimeError, match="scales and zeros"):
        gemm(x, p, s[:, :-1].contiguous(), z, g)
    with pytest.raises(RuntimeError, match="packed must have shape"):
        gemm(x, p[:, :-1].contiguous(), s, z, g)
    with pytest.raises(ValueError, match="group_size"):
        gemm(x, p, s, z, 0)


@cuda
@torch.inference_mode()
def test_gemm_graph_replay_nondefault_stream():
    args, ref = _case(33, 35, 384, 128, 0, torch.float16, "cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gemm(*args)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = gemm(*args)
    graph.replay()
    torch.testing.assert_close(result.cpu(), ref, atol=0.001, rtol=0.002)
    args[0].zero_()
    graph.replay()
    assert result.count_nonzero().item() == 0
