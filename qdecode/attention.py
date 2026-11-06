"""因果注意力。Q 表示当前块，K/V 包含历史缓存和当前块。"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F


Backend = Literal["auto", "torch", "sdpa", "flash", "flash2", "flash4"]
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> None:
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Q/K/V 须为 [B,H,T,D]，且 K、V 形状相同")
    if min(*q.shape, *k.shape) <= 0:
        raise ValueError("不接受空批次、空序列或零维度注意力头")
    if q.size(0) != k.size(0) or q.size(-1) != k.size(-1):
        raise ValueError("Q/K/V 的批次大小和头维度必须一致")
    if q.size(1) % k.size(1) or q.size(2) > k.size(2):
        raise ValueError("要求 Hq 是 Hkv 的整数倍，且 Tq <= Tkv")
    if q.dtype not in _DTYPES or not q.dtype == k.dtype == v.dtype:
        raise TypeError("Q/K/V 须使用相同的 FP16、BF16、FP32 或 FP64 类型")
    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V 必须在同一设备上")
    if mask is None:
        return
    if mask.device != q.device:
        raise ValueError("mask 须与 Q 在同一设备上")
    if mask.dtype != torch.bool and mask.dtype not in _DTYPES:
        raise TypeError("mask 须为布尔可见性或浮点加性偏置")
    shape = (*q.shape[:-1], k.size(-2))
    if mask.ndim > 4 or any(
        a not in (1, b) for a, b in zip(reversed(mask.shape), reversed(shape))
    ):
        raise ValueError(f"mask {tuple(mask.shape)} 无法广播至 {shape}")


def _mask_for_block(
    q: Tensor, k: Tensor, mask: Tensor | None
) -> tuple[Tensor | None, Tensor | None]:
    """合并因果约束和外部掩码，返回可安全计算的掩码与空行标记。"""
    tq, tk = q.size(-2), k.size(-2)
    if tq > 1:
        # 当前块第 i 个查询在整个缓存中的位置为 tk - tq + i。
        rows = torch.arange(tq, device=q.device) + (tk - tq)
        visible = torch.arange(tk, device=q.device) <= rows[:, None]
        if mask is None:
            return visible, None
        if mask.dtype == torch.bool:
            mask = visible & mask
        else:
            mask = torch.where(visible, mask, -torch.inf)
    if mask is None:
        # 单 token 解码时，缓存里的每个位置都已可见。
        return None, None

    # SDPA 的掩码至少需要查询和键两个维度，单 token 解码也要保留它们。
    if mask.ndim < 2:
        mask = mask.reshape(1, -1)
    # 空行先以无约束的形式执行，避免 softmax([-inf, ...]) 产生 NaN。
    # 最后再把对应输出清零，这也让梯度路径保持有限。
    if mask.dtype == torch.bool:
        empty = ~mask.any(dim=-1, keepdim=True)
        return mask | empty, empty
    mask = mask.to(torch.float64 if q.dtype == torch.float64 else torch.float32)
    empty = torch.isneginf(mask).all(dim=-1, keepdim=True)
    return mask.masked_fill(empty, 0.0), empty


def _reference(
    q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, softcap: float | None
) -> Tensor:
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = (q.to(acc) @ k.to(acc).transpose(-1, -2)) * (q.size(-1) ** -0.5)
    if softcap is not None:
        # 先封顶再加偏置。若顺序反过来，tanh 会把 -inf 变成有限值。
        scores = softcap * torch.tanh(scores / softcap)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        else:
            scores = scores + mask
    return (scores.softmax(dim=-1) @ v.to(acc)).to(q.dtype)


@lru_cache(maxsize=3)
def _load_flash(backend: str):
    """只在明确选择外部内核时加载扩展，CPU 环境无须安装它们。"""
    if backend in ("flash", "flash2"):
        try:
            import flash_attn
            from flash_attn import flash_attn_func
        except ImportError as exc:
            if backend == "flash2":
                raise ImportError("flash2 需要可加载的 flash-attn >= 2.1") from exc
        else:
            version = re.match(r"^(\d+)\.(\d+)", getattr(flash_attn, "__version__", ""))
            if not version or tuple(map(int, version.groups())) < (2, 1):
                raise RuntimeError("右下角对齐的因果掩码要求 flash-attn >= 2.1")
            return flash_attn_func
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError as exc:
        raise ImportError("未找到可用的 FlashAttention 后端，可改用 auto") from exc
    return flash_attn_func


def _flash(q: Tensor, k: Tensor, v: Tensor, backend: str) -> Tensor:
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("FlashAttention 需要 CUDA 上的 FP16 或 BF16 张量")
    fn = _load_flash(backend)
    # 外部接口为 [B,T,H,D]。保留紧凑 KV 头，仅对非连续的头维做拷贝。
    args = [x.transpose(1, 2) for x in (q, k, v)]
    args = [x if x.stride(-1) == 1 else x.contiguous() for x in args]
    out = fn(*args, causal=True)
    if isinstance(out, tuple):  # CuTe 接口可能同时返回 logsumexp。
        out = out[0]
    return out.transpose(1, 2).contiguous()


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    backend: Backend = "auto",
    softcap: float | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """计算形状为 [B,Hq,Tq,D] 的因果注意力，不修改 KV 缓存。

    mask 可广播到 [B,Hq,Tq,Tkv]。True 表示允许关注，浮点值加到分数上，
    负无穷表示屏蔽。softcap 使用正数，None 表示关闭。全屏蔽行输出为零。
    """
    _validate(q, k, v, mask)
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0):
        raise ValueError("softcap 必须是正有限数或 None")
    if backend == "auto":
        backend = "torch" if softcap is not None else "sdpa"
    if backend in ("flash", "flash2", "flash4"):
        if mask is not None or softcap is not None:
            raise ValueError("外部 FlashAttention 路径仅接收纯因果掩码，请改用 auto")
        return _flash(q, k, v, backend)
    if backend not in ("torch", "sdpa"):
        raise ValueError(f"未知注意力后端 {backend!r}")
    if backend == "sdpa" and softcap is not None:
        raise ValueError("SDPA 无法在 softmax 前封顶，请改用 auto 或 torch")

    groups = q.size(1) // k.size(1)
    # CUDA SDPA 支持原生 GQA，逐 token 解码时无需在 Python 中扩展整份 KV。
    native_gqa = backend == "sdpa" and q.is_cuda and groups > 1
    if groups > 1 and not native_gqa:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

    # SDPA 的 is_causal 在非方阵上按左上角对齐，仅完整预填充时可直接用。
    causal = backend == "sdpa" and mask is None and q.size(-2) == k.size(-2)
    bias, empty = (None, None) if causal else _mask_for_block(q, k, mask)
    if backend == "torch":
        out = _reference(q, k, v, bias, softcap)
    else:
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=causal, enable_gqa=native_gqa
        )
    return out if empty is None else out.masked_fill(empty, 0.0)
