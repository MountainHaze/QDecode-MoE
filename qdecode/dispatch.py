"""W4A16 离线选核。推理时不计时、不读盘，也不改变当前 CUDA 流。"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import torch


KERNELS = ("gemv", "gemm", "torch")
MODES = ("auto", "legacy", *KERNELS)
SCHEMA = 1
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def environment(device: torch.device) -> dict:
    """同型号的双卡可以共享表。更新内核或 PyTorch 后应重新测量。"""
    source = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("csrc/gemm.cu", "csrc/gemv.cu", "csrc/binding.cpp", "cuda_ext.py", "quant.py"):
        digest.update((source / name).read_bytes().replace(b"\r\n", b"\n"))
    return {
        "gpu": torch.cuda.get_device_name(device),
        "sm": list(torch.cuda.get_device_capability(device)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "source_sha256": digest.hexdigest(),
    }


def fastest(timings: dict) -> str:
    """按通过数值核验的 eager 投影中位耗时选核，拒绝残缺或异常记录。"""
    if not isinstance(timings, dict) or set(timings) != set(KERNELS):
        raise ValueError("调优记录必须包含 gemv、gemm 和 torch")
    for value in timings.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("无效的调优耗时")
    return min(KERNELS, key=timings.__getitem__)


@dataclass(frozen=True, slots=True, eq=False)
class W4Dispatch:
    """同一模型共享一张只读表，键为本卡投影的 M、N、K、分组宽度和精度。"""

    mode: str = "auto"
    table: Mapping = field(default_factory=dict, kw_only=True, repr=False)
    digest: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.mode not in MODES or (self.table and self.mode != "auto"):
            raise ValueError("调优表只能搭配 auto，或核函数名称无效")
        if any(op not in KERNELS for op in self.table.values()):
            raise ValueError("调优表含未知内核")
        object.__setattr__(self, "table", MappingProxyType(dict(self.table)))

    def __deepcopy__(self, memo):
        # 图捕获依赖于策略不可变，模型副本也可以共享这张表。
        return self

    @classmethod
    def from_file(cls, path, device):
        payload = Path(path).read_bytes()
        data = json.loads(payload)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError("不支持的调优表版本")
        if data.get("environment") != environment(device):
            raise ValueError("调优表与 GPU、CUDA、PyTorch 或源码不匹配，请重新调优")
        records = data.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("调优记录不能为空")
        table = {}
        for row in records:
            if not isinstance(row, dict) or row.get("validated") is not True:
                raise ValueError("缺少数值核验记录")
            dims = tuple(row.get(field) for field in ("m", "n", "k", "group_size"))
            if any(type(dim) is not int or dim <= 0 for dim in dims):
                raise ValueError("无效的投影形状")
            dtype = row.get("dtype")
            if not isinstance(dtype, str) or dtype not in _DTYPES:
                raise ValueError("无效的调优精度")
            key = (*dims, _DTYPES[dtype])
            winner = fastest(row.get("median_ms"))
            if key in table or row.get("winner") != winner:
                raise ValueError("形状重复或选核结果与计时不一致")
            table[key] = winner
        return cls(table=table, digest=hashlib.sha256(payload).hexdigest())

    def select(self, m, n, k, group_size, dtype, *, sm_major):
        if m == 0 or dtype not in (torch.float16, torch.bfloat16):
            return "torch"
        if self.mode == "auto":
            op = self.table.get((m, n, k, group_size, dtype))
            if op is None:
                op = "gemv" if m <= 8 else "gemm"
        elif self.mode == "legacy":
            op = "gemv" if m <= 8 else "torch"
        else:
            op = self.mode
        if op == "gemm" and sm_major < 8:
            if self.mode == "gemm":
                raise ValueError("强制 GEMM 需要 SM80 或以上 GPU")
            return "torch"
        return op

    def describe(self):
        return {"mode": self.mode, "entries": len(self.table), "table_sha256": self.digest}


DEFAULT_DISPATCH = W4Dispatch()


@lru_cache(maxsize=None)
def sm_major(device: torch.device) -> int:
    # 这里传入输入张量的具体设备，避免缓存“当前设备”这种会变化的别名。
    return torch.cuda.get_device_capability(device)[0]
