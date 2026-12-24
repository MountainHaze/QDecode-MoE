"""捕获固定形状的 W4 投影，支持在同一张图中计算共享输入的 Q/K/V。"""

from __future__ import annotations

from threading import Lock

import torch
from torch import Tensor

from .quant import W4Linear


# 同一进程一次只能捕获一张图。应用还需在启动服务前完成构造，避免其他 CUDA 作业。
_capture_lock = Lock()


def _binding(layer: W4Linear) -> tuple:
    """图内的指针和分派路径已经固定，重放不会再次进入 Python 的 forward。"""
    buffers = (layer.packed, layer.scales, layer.zeros, layer.input_scale, layer.bias)
    return (
        id(layer), layer.in_features, layer.out_features, layer.group_size, layer.use_cuda_kernel,
        id(getattr(layer, "dispatch", None)),
        tuple(
            None if t is None else (id(t), t.data_ptr(), t.device, t.dtype, t.shape, t.stride())
            for t in buffers
        ),
    )


class W4ProjectionGraph:
    """构造时预热并捕获一次，随后用 graph(x) 重放，返回独立的输出张量。

    每个实例绑定一个 W4Linear 或共享输入的投影元组。enabled=False 显式走 eager，
    可用于 CPU 对照。捕获失败直接抛出原始异常，不把回退时间计为图执行时间。
    """

    @torch.inference_mode()
    def __init__(
        self, layer: W4Linear | tuple[W4Linear, ...], example: Tensor, *,
        warmup: int = 3, enabled: bool = True
    ) -> None:
        self._single = not isinstance(layer, tuple)
        self._layers = (layer,) if self._single else layer
        if not self._layers or not all(isinstance(op, W4Linear) for op in self._layers):
            raise TypeError("需要 W4Linear 投影层")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1:
            raise ValueError("warmup 必须是正整数")
        if not example.numel() or not example.ndim or any(
            example.shape[-1] != op.in_features for op in self._layers
        ):
            raise ValueError("需要非空的 [..., in_features] 示例输入")
        self._shape = example.shape
        self._device = self._layers[0].scales.device
        self._dtype = self._layers[0].scales.dtype
        if any((op.scales.device, op.scales.dtype) != (self._device, self._dtype)
               for op in self._layers):
            raise ValueError("共享输入的投影必须使用同一设备和精度")
        self._validate(example)
        self._graph = None
        if not enabled:
            return
        if not example.is_cuda or self._dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("捕获需要 CUDA 上的 FP16 或 BF16 投影，普通前向请使用 enabled=False")

        self._lock = Lock()
        self._signature = tuple(_binding(op) for op in self._layers)
        # 直到图被释放前都保留捕获用的权重与策略，防止对象替换后地址被复用。
        self._buffers = tuple(buf for op in self._layers for buf in op.buffers())
        self._dispatch = tuple(op.dispatch for op in self._layers)
        with _capture_lock, torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("不能在已有 CUDA Graph 捕获中构造投影图")
            stream = self._stream = torch.cuda.Stream(device=self._device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # 预热和捕获使用同一条非默认流。JIT 编译、动态加载都应在捕获前完成。
                for buf in self._buffers:
                    buf.record_stream(stream)
                example.record_stream(stream)
                self._input = torch.empty_like(example, memory_format=torch.contiguous_format)
                self._input.copy_(example)
                for _ in range(warmup):
                    for op in self._layers:
                        op(self._input)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                # 各投影沿用自己的输入缩放和偏置，只共享原始激活和图启动。
                self._outputs = tuple(op(self._input) for op in self._layers)
            self._graph = graph

    @property
    def captured(self) -> bool:
        return self._graph is not None

    def _validate(self, x: Tensor) -> None:
        if x.shape != self._shape or x.device != self._device or x.dtype != self._dtype:
            raise ValueError(
                f"投影输入必须匹配形状 {tuple(self._shape)}、设备 {self._device} 和类型 {self._dtype}"
            )
        if x.requires_grad:
            raise ValueError("投影图仅用于推理，请先分离需要梯度的输入")

    @torch.inference_mode()
    def __call__(self, x: Tensor, *, layers=None) -> Tensor | tuple[Tensor, ...]:
        self._validate(x)
        if layers is not None and tuple(layers) != self._layers:
            raise RuntimeError("投影模块已替换，请重新捕获")
        if self._graph is None:
            outputs = tuple(op(x) for op in self._layers)
            return outputs[0] if self._single else outputs
        # 锁保护主机上的提交顺序，专用流保证不同调用方不会并发读写同一组静态缓冲。
        with self._lock, torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("不能在外层 CUDA Graph 捕获中重放投影图")
            if tuple(_binding(op) for op in self._layers) != self._signature:
                raise RuntimeError("投影权重地址或调度配置已变化，请重新捕获")
            caller = torch.cuda.current_stream()
            self._stream.wait_stream(caller)
            with torch.cuda.stream(self._stream):
                # 流间等待保证依赖顺序，record_stream 保证异步使用期间存储不会被回收。
                x.record_stream(self._stream)
                self._input.copy_(x)
                self._graph.replay()
                # 下一次重放会覆盖图内输出，持有上一次结果的调用方必须拿到独立副本。
                outputs = tuple(t.clone() for t in self._outputs)
            caller.wait_stream(self._stream)
            for result in outputs:
                result.record_stream(caller)
            return outputs[0] if self._single else outputs


@torch.inference_mode()
def capture_qkv(model) -> None:
    """在加载完成后为每层固定的单 token Q/K/V 投影各捕获一张图。"""
    weight = model.embed_tokens.weight
    example = weight.new_zeros((1, 1, weight.shape[1]))
    # 捕获期间不触碰 KV 缓存、MoE 路由或 NCCL。全部捕获成功后再启用。
    graphs = []
    for block in model.layers:
        attn = block.self_attn
        graphs.append(W4ProjectionGraph((attn.q_proj, attn.k_proj, attn.v_proj), example))
    for block, graph in zip(model.layers, graphs):
        block.self_attn.qkv_graph = graph
