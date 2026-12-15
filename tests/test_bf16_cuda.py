"""解码内核的 BF16 对照，独立于稠密模型的十组 FP16 对照。"""

import os

import pytest
import torch

from qdecode.cuda_ext import gemv
from qdecode.quant import _pack


@pytest.mark.skipif(os.getenv("QDECODE_TEST_CUDA") != "1" or not torch.cuda.is_available(),
                    reason="需要显式启用 CUDA 测试")
@pytest.mark.parametrize("k", [384, 768, 896, 897])
@torch.no_grad()
def test_bf16_native_projection(k):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("当前 GPU 不支持 BF16")
    gen = torch.Generator().manual_seed(k)
    n, g = 35, (k + 127) // 128
    codes = torch.randint(16, (n, k), generator=gen, dtype=torch.uint8)
    packed = _pack(codes).cuda()
    zeros = torch.randint(16, (n, g), generator=gen, dtype=torch.uint8)
    scale = (torch.rand(n, g, generator=gen) * 0.02).bfloat16()
    x = (torch.randn(3, k, generator=gen) * 0.2).bfloat16()
    index = torch.arange(k) // 128
    w = (codes.float() - zeros[:, index].float()) * scale[:, index].float()
    expected = (x.float() @ w.T).bfloat16()
    observed = gemv(x.cuda(), packed, scale.cuda(), zeros.cuda(), 128)
    assert observed.dtype == torch.bfloat16
    torch.testing.assert_close(observed.cpu(), expected, rtol=0.01, atol=0.002)
