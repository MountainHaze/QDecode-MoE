"""W4A16 推理算子。只在首次显式调用时编译，不在包导入阶段探测 GPU。"""

import os
from pathlib import Path
from threading import Lock

import torch

_loaded = False
_load_lock = Lock()


def load_extension() -> None:
    """按 PyTorch 标准的架构和缓存环境变量构建扩展，同一进程只注册一次。"""
    global _loaded
    if _loaded:
        return
    with _load_lock:
        if _loaded:
            return
        if torch.version.cuda is None:
            raise RuntimeError("W4A16 扩展需要 CUDA 版 PyTorch")
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "csrc"
        # CUDA 编译单元仅引用 CUDA 头文件，避免 nvcc 解析 PyTorch 的绑定代码。
        load(
            name="qdecode_w4a16",
            sources=[str(src / file) for file in ("binding.cpp", "gemv.cu", "gemm.cu")],
            extra_cflags=["/O2", "/utf-8"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo"],
            with_cuda=True,
            is_python_module=False,
            verbose=os.environ.get("QDECODE_BUILD_VERBOSE") == "1",
        )
        _loaded = True


def _prepare_native(op: str, x: torch.Tensor, scales: torch.Tensor, group_size: int) -> None:
    if not x.is_cuda:
        raise ValueError(f"{op} 需要 CUDA 输入，请在 CPU 上使用参考实现")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size 必须为正整数")
    if torch.is_grad_enabled() and (x.requires_grad or scales.requires_grad):
        raise RuntimeError(f"仅支持推理，请在 torch.inference_mode() 中调用 {op}")
    load_extension()


def gemv(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """计算 x @ dequant(packed).T，输入和输出为同类型的连续 FP16 或 BF16 矩阵。

    packed 的 int32 字中最低四位对应最小的 K 索引；各输出通道独立分组。
    仅用于推理，不实现反向传播。输入设备的当前 CUDA 流决定执行顺序。
    """
    _prepare_native("gemv", x, scales, group_size)
    return torch.ops.qdecode_native.gemv(x, packed, scales, zeros, group_size)


def gemm(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """SM80 及以上的分块 W4A16 Tensor Core 矩阵乘法。

    沿用 gemv 的布局和当前 CUDA 流。每块权重先舍入为与激活相同的 FP16 或
    BF16，再经 WMMA 做 FP32 累加。调用方在捕获 CUDA Graph 之前应完成预热。
    """
    _prepare_native("gemm", x, scales, group_size)
    return torch.ops.qdecode_native.gemm(x, packed, scales, zeros, group_size)
