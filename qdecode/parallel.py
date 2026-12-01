"""单进程单卡 TP。线性层方向按数学 Y = XW 命名，存盘权重是 [out, in]。"""

import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist


COLUMN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
          "mlp.gate_proj", "mlp.up_proj")
ROW = ("self_attn.o_proj", "mlp.down_proj")


@dataclass(frozen=True)
class Parallel:
    rank: int = 0
    size: int = 1

    def __post_init__(self):
        if self.size < 1 or not 0 <= self.rank < self.size:
            raise ValueError("无效的 TP rank 或并行度")

    def bounds(self, length):
        if length % self.size:
            raise ValueError(f"维度 {length} 不能被 TP={self.size} 整除")
        width = length // self.size
        return self.rank * width, (self.rank + 1) * width

    def slice(self, value, dim):
        a, b = self.bounds(value.shape[dim])
        return value.narrow(dim, a, b - a).contiguous()

    def sum(self, partial):
        # 只在行并行投影之后归约，避免重复叠加残差或偏置。
        if self.size > 1:
            dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        return partial

    def maximum(self, local):
        # O/down 的输入按 K 切分。逐 token 量化必须使用切分前的全局绝对最大值。
        if self.size > 1:
            dist.all_reduce(local, op=dist.ReduceOp.MAX)
        return local

    def check_tokens(self, ids):
        # 不从 rank 0 广播答案，否则会掩盖不同 rank 的解码差异。
        if self.size > 1:
            ids = ids.contiguous()
            parts = [torch.empty_like(ids) for _ in range(self.size)]
            dist.all_gather(parts, ids)
            if not all(torch.equal(parts[0], v) for v in parts[1:]):
                raise RuntimeError("不同 rank 的 token 序列不一致")

    def gather(self, value):
        if self.size == 1:
            return [value]
        result = [None] * self.size
        dist.all_gather_object(result, value)
        return result

    def barrier(self):
        if self.size > 1:
            dist.barrier()


@contextmanager
def session(device_type="cuda"):
    """torchrun 负责创建进程。只销毁当前上下文自行创建的进程组。"""
    n = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请安装 GPU 版 PyTorch，或用 --device cpu 做小模型检查")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    elif device_type == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("device 必须为 cpu 或 cuda")
    created = n > 1 and not dist.is_initialized()
    if created:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        tp = Parallel(dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else Parallel()
        yield tp, device
    finally:
        if created:
            dist.destroy_process_group()
