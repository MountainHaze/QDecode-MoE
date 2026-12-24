"""按输出通道分块量化线性层。参考实现保留 PyTorch 路径，便于逐层对照。"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .dispatch import DEFAULT_DISPATCH, W4Dispatch, sm_major


def _blocks(n: int, k: int) -> Iterator[slice]:
    # 限制单次展开的权重元素数。比如 K=8192 时，每块最多 128 行。
    step = max(1, (1 << 20) // k)
    for start in range(0, n, step):
        yield slice(start, min(start + step, n))


def _check_group(group_size: int) -> None:
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size 必须是正整数")


def _store_scale(step: Tensor, dtype: torch.dtype) -> Tensor:
    # 用最终存储精度的步长计算量化码，避免写入半精度后才触发舍入误差。
    info = torch.finfo(dtype)
    nonzero = step.clamp(min=info.tiny * info.eps, max=info.max)
    return torch.where(step == 0, 1.0, nonzero).to(dtype)


def _pack(codes: Tensor) -> Tensor:
    """每行独立打包，K 轴上的第一个值占据最低四位。"""
    n, k = codes.shape
    words = F.pad(codes, (0, (-k) % 8)).reshape(n, -1, 8).int()
    shifts = torch.arange(8, dtype=torch.int32, device=codes.device) * 4
    return (words << shifts).sum(dim=-1, dtype=torch.int32)


def _restore(
    packed: Tensor, scales: Tensor, zeros: Tensor, k: int, group_size: int
) -> Tensor:
    shifts = torch.arange(8, dtype=torch.int32, device=packed.device) * 4
    # 有符号右移可能引入高位 1，掩码只保留当前 nibble。
    codes = ((packed.unsqueeze(-1) >> shifts) & 15).flatten(1)[:, :k]
    groups = torch.arange(k, device=packed.device) // group_size
    centered = codes - zeros.index_select(1, groups).int()
    return centered.to(scales.dtype) * scales.index_select(1, groups)


def _quant4(
    weight: Tensor, input_scale: Tensor, group_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    n, k = weight.shape
    g = min(group_size, k)
    w = weight.float() * input_scale.float()
    grouped = F.pad(w, (0, (-k) % g)).view(n, -1, g)
    # 让区间包含 0，尾组所补的 0 不改变范围，单边常量组也可正确还原。
    low = grouped.amin(dim=-1).clamp_max(0)
    high = grouped.amax(dim=-1).clamp_min(0)
    scales = _store_scale((high - low) / 15, weight.dtype)
    step = scales.float()
    zeros = (-low / step).round().clamp_(0, 15).to(torch.uint8)
    codes = (grouped / step[..., None]).round_().add_(zeros[..., None]).clamp_(0, 15)
    return _pack(codes.flatten(1)[:, :k].byte()), scales, zeros


def _samples(calibration: Tensor, weight: Tensor) -> Tensor:
    """均匀选取最多 256 行，避免长上下文校准时保留完整的中间输出。"""
    if calibration.ndim == 0 or calibration.shape[-1] != weight.shape[1]:
        raise ValueError("校准样本的最后一维必须是 in_features")
    if not calibration.numel() or not calibration.is_floating_point():
        raise ValueError("请传入非空浮点校准样本，或指定 calibration=None")
    x = calibration.reshape(-1, weight.shape[1])
    if len(x) > 256:
        rows = torch.linspace(0, len(x) - 1, 256, device=x.device).long()
        x = x.index_select(0, rows)
    x = x.to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("校准数据中存在非有限值")
    return x


def _select_scale(
    weight: Tensor,
    x: Tensor,
    group_size: int,
    *,
    mean_abs: Tensor | None = None,
    chunk_rows: int = 256,
) -> Tensor:
    """对每个候选缩放向量实际量化，用线性层输出的平方误差选优。"""
    n, k = weight.shape
    # MoE 路径的 mean_abs 来自全部位置，x 只存放每条样本的代表位置。
    a = (x.abs().mean(dim=0) if mean_abs is None else mean_abs).clamp_min(1e-6)
    a = a / (a.amin() * a.amax()).sqrt()
    candidates = torch.stack([a.pow(r).clamp_(1 / 16, 16) for r in (0, 0.25, 0.5, 0.75, 1)])
    candidates = candidates.to(weight.dtype)
    # 候选 0 是全 1 基线；损失相同（如校准数据全零）时优先保留原始尺度。
    losses = torch.zeros(len(candidates), device=weight.device, dtype=torch.float32)
    for start in range(0, len(x), chunk_rows):
        probe = x[start : start + chunk_rows].to(device=weight.device, dtype=torch.float32)
        inputs = (probe.to(weight.dtype)[None] / candidates[:, None]).float()
        for rows in _blocks(n, k):
            w = weight[rows]
            ref = F.linear(probe, w.float())
            for i, scale in enumerate(candidates):
                packed, steps, zeros = _quant4(w, scale, group_size)
                restored = _restore(packed, steps, zeros, k, group_size)
                pred = F.linear(inputs[i], restored.float())
                losses[i] += (pred - ref).square().sum()
    losses = torch.nan_to_num(losses, nan=float("inf"), posinf=float("inf"))
    return candidates[losses.argmin()].clone()


class _QuantLinear(nn.Module):
    """量化参数都是 buffer，保存时不依赖 Python 模块对象或可执行代码。"""

    def __init__(self, n: int, k: int, input_scale: Tensor, bias: Tensor | None):
        super().__init__()
        if n < 1 or k < 1 or input_scale.shape != (k,):
            raise ValueError("输入缩放长度与权重不匹配，或权重为空")
        if input_scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("输入缩放仅支持 FP16、BF16、FP32")
        if bias is not None and (
            bias.shape != (n,) or bias.device != input_scale.device or bias.dtype != input_scale.dtype
        ):
            raise ValueError("偏置的形状、设备或类型不匹配")
        self.in_features, self.out_features = k, n
        self.register_buffer("input_scale", input_scale.detach().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().contiguous())

    def _prepare(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.in_features or not x.is_floating_point():
            raise ValueError("需要形状为 [..., in_features] 的浮点输入")
        if x.device != self.input_scale.device:
            raise ValueError("输入与权重应位于同一设备")
        return x.reshape(-1, self.in_features) / self.input_scale.to(x.dtype)

    def _finish(self, x: Tensor, y: Tensor) -> Tensor:
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.view(*x.shape[:-1], self.out_features)


class W4Linear(_QuantLinear):
    """按输入通道分组的非对称 INT4 权重，支持 FP16 或 BF16 融合解码。"""

    def __init__(
        self,
        packed: Tensor,
        scales: Tensor,
        zeros: Tensor,
        *,
        in_features: int,
        group_size: int = 128,
        input_scale: Tensor | None = None,
        bias: Tensor | None = None,
        use_cuda_kernel: bool = False,
    ):
        _check_group(group_size)
        n, k = packed.shape[0], in_features
        if input_scale is None:
            input_scale = scales.new_ones((k,))
        super().__init__(n, k, input_scale, bias)
        if packed.dtype != torch.int32 or zeros.dtype != torch.uint8:
            raise TypeError("W4 权重应为 int32，零点应为 uint8")
        if packed.shape != (n, (k + 7) // 8):
            raise ValueError("packed 每行需要 ceil(in_features / 8) 个字")
        if scales.shape != (n, (k + group_size - 1) // group_size) or zeros.shape != scales.shape:
            raise ValueError("缩放和零点的分组形状不匹配")
        if scales.dtype != input_scale.dtype or any(
            t.device != input_scale.device for t in (packed, scales, zeros)
        ):
            raise ValueError("W4 存储设备或缩放类型不一致")
        self.group_size = group_size
        self.use_cuda_kernel = use_cuda_kernel
        # 表由模型加载器共享，不写入权重存档。单独构造的算子沿用自动选择。
        self.dispatch: W4Dispatch = DEFAULT_DISPATCH
        self.register_buffer("packed", packed.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.register_buffer("zeros", zeros.detach().contiguous())

    @classmethod
    def from_packed(cls, packed: Tensor, scales: Tensor, zeros: Tensor, **kwargs) -> W4Linear:
        """按本项目打包约定恢复权重，无需先分配同尺寸的浮点层。"""
        return cls(packed, scales, zeros, **kwargs)

    def _restore_rows(self, rows: slice) -> Tensor:
        return _restore(
            self.packed[rows], self.scales[rows], self.zeros[rows], self.in_features, self.group_size
        )

    def dequantize(self) -> Tensor:
        """仅用于对照。返回缩放空间内的完整权重，输入应先除以 input_scale。"""
        dense = self.scales.new_empty((self.out_features, self.in_features))
        for rows in _blocks(self.out_features, self.in_features):
            dense[rows] = self._restore_rows(rows)
        return dense

    def forward(self, x: Tensor) -> Tensor:
        flat = self._prepare(x)
        op = "torch"
        if (
            self.use_cuda_kernel
            and flat.is_cuda
            and flat.dtype == self.scales.dtype
            and flat.dtype in (torch.float16, torch.bfloat16)
            and flat.shape[0] > 0
        ):
            # 对 MoE 而言 M 是当前专家收到的行数，不能拿整批 token 数代替。
            op = self.dispatch.select(
                flat.shape[0], self.out_features, self.in_features, self.group_size, flat.dtype,
                sm_major=sm_major(flat.device),
            )
        if op != "torch":
            from .cuda_ext import gemm, gemv

            kernel = gemv if op == "gemv" else gemm
            y = kernel(flat.contiguous(), self.packed, self.scales, self.zeros, self.group_size)
        else:
            y = flat.new_empty((len(flat), self.out_features))
            for rows in _blocks(self.out_features, self.in_features):
                y[:, rows] = F.linear(flat, self._restore_rows(rows).to(flat.dtype))
        return self._finish(x, y)


def _w4_linear(
    weight: Tensor,
    bias: Tensor | None,
    x: Tensor | None,
    group_size: int,
    use_cuda_kernel: bool,
    *,
    mean_abs: Tensor | None = None,
    chunk_rows: int = 256,
) -> W4Linear:
    _check_group(group_size)
    n, k = weight.shape
    input_scale = (
        weight.new_ones((k,)) if x is None
        else _select_scale(weight, x, group_size, mean_abs=mean_abs, chunk_rows=chunk_rows)
    )
    packed = weight.new_empty((n, (k + 7) // 8), dtype=torch.int32)
    scales = weight.new_empty((n, (k + group_size - 1) // group_size))
    zeros = torch.empty_like(scales, dtype=torch.uint8)
    for rows in _blocks(n, k):
        packed[rows], scales[rows], zeros[rows] = _quant4(weight[rows], input_scale, group_size)
    return W4Linear.from_packed(
        packed, scales, zeros, in_features=k, group_size=group_size,
        input_scale=input_scale, bias=bias, use_cuda_kernel=use_cuda_kernel,
    )


@torch.no_grad()
def quantize_w4_with_stats(
    linear: nn.Linear,
    mean_abs: Tensor,
    probes: Tensor,
    *,
    group_size: int,
    chunk_rows: int = 256,
) -> W4Linear:
    """复用流式统计，按块读取全部代表行，绕过稠密路径的 256 行抽样上限。"""
    k = linear.in_features
    if mean_abs.shape != (k,) or probes.ndim != 2 or probes.shape[1] != k:
        raise ValueError("统计向量和代表行的输入维度必须与投影一致")
    if chunk_rows < 1 or not len(probes):
        raise ValueError("代表行数和 chunk_rows 必须为正")
    mean_abs = mean_abs.to(device=linear.weight.device, dtype=torch.float32)
    return _w4_linear(
        linear.weight, linear.bias, probes, group_size, False,
        mean_abs=mean_abs, chunk_rows=chunk_rows,
    )


def _eight_dtype(mode: str) -> torch.dtype:
    if mode == "w8a8":
        return torch.int8
    if mode == "fp8" and hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn
    raise ValueError(f"当前 PyTorch 不支持量化模式 {mode!r}")


def _encode_rows(
    values: Tensor, code_dtype: torch.dtype, scale_dtype: torch.dtype, *, tp=None
) -> tuple[Tensor, Tensor]:
    """沿最后一维量化。权重每个输出通道一个步长，激活每个 token 一个步长。"""
    limit = 127 if code_dtype == torch.int8 else torch.finfo(code_dtype).max
    peak = values.abs().amax(dim=1)
    if tp is not None:
        peak = tp.maximum(peak)
    scales = _store_scale(peak / limit, scale_dtype)
    codes = (values / scales.float()[:, None]).clamp_(-limit, limit)
    if code_dtype == torch.int8:
        codes.round_()
    # E4M3 由 PyTorch 转换时舍入，提前截断可避免溢出成为 NaN。
    return codes.to(code_dtype), scales


class _EightBitLinear(_QuantLinear):
    """以 INT8 或 E4M3 存储和量化，参考路径在 FP32 中计算点积。"""

    def __init__(
        self, qweight: Tensor, scales: Tensor, input_scale: Tensor, bias: Tensor | None
    ):
        n, k = qweight.shape
        super().__init__(n, k, input_scale, bias)
        if scales.shape != (n,) or scales.dtype != input_scale.dtype:
            raise ValueError("8 位权重需要每个输出通道一个同类型步长")
        if scales.device != input_scale.device or qweight.device != scales.device:
            raise ValueError("8 位权重与缩放向量必须位于同一设备")
        self.register_buffer("qweight", qweight.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.input_tp = None

    def dequantize(self) -> Tensor:
        return self.qweight.to(self.scales.dtype) * self.scales[:, None]

    def forward(self, x: Tensor) -> Tensor:
        flat = self._prepare(x)
        qx, sx = _encode_rows(flat.float(), self.qweight.dtype, torch.float32, tp=self.input_tp)
        out = flat.new_empty((len(flat), self.out_features))
        # 避免外部 autocast 将整数量级的累加转为 FP16，导致中间值溢出。
        with torch.autocast(device_type=x.device.type, enabled=False):
            activations = qx.float()
            for rows in _blocks(self.out_features, self.in_features):
                dot = F.linear(activations, self.qweight[rows].float())
                out[:, rows] = dot.mul_(sx[:, None]).mul_(self.scales[rows].float())
        return self._finish(x, out)


def _eight_linear(
    weight: Tensor, bias: Tensor | None, x: Tensor | None, mode: str
) -> _EightBitLinear:
    code_dtype = _eight_dtype(mode)
    n, k = weight.shape
    input_scale = weight.new_ones((k,))
    if x is not None and mode == "w8a8":
        # SmoothQuant 取 alpha=0.5；无信号的通道保持原尺度。
        a = x.abs().amax(dim=0)
        w = torch.zeros_like(a)
        for rows in _blocks(n, k):
            w = torch.maximum(w, weight[rows].float().abs().amax(dim=0))
        smooth = (a / w.clamp_min(1e-8)).sqrt().clamp_(1 / 64, 64)
        input_scale = torch.where((w > 0) & (a > 0), smooth, 1.0).to(weight.dtype)

    qweight = weight.new_empty((n, k), dtype=code_dtype)
    scales = weight.new_empty((n,))
    for rows in _blocks(n, k):
        scaled = weight[rows].float() * input_scale.float()
        qweight[rows], scales[rows] = _encode_rows(scaled, code_dtype, weight.dtype)
    return _EightBitLinear(qweight, scales, input_scale, bias)


@torch.no_grad()
def quantize_linear(
    linear: nn.Linear,
    mode: str,
    *,
    calibration: Tensor | None = None,
    group_size: int = 128,
    use_cuda_kernel: bool = False,
) -> nn.Module:
    weight = linear.weight
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not weight.numel():
        raise ValueError("需要非空的 FP16、BF16 或 FP32 线性层")
    x = None if calibration is None or mode == "fp8" else _samples(calibration, weight)
    if mode == "w4a16":
        return _w4_linear(weight, linear.bias, x, group_size, use_cuda_kernel)
    if mode in ("w8a8", "fp8"):
        return _eight_linear(weight, linear.bias, x, mode)
    raise ValueError(f"未知量化模式 {mode!r}")


def linear_from_state_dict(
    state: Mapping[str, Tensor],
    mode: str,
    *,
    group_size: int = 128,
    use_cuda_kernel: bool = False,
) -> nn.Module:
    """state 使用层内键名，mode 和 group_size 由模型配置文件提供。"""
    args = dict(input_scale=state["input_scale"], bias=state.get("bias"))
    if mode == "w4a16":
        return W4Linear.from_packed(
            state["packed"], state["scales"], state["zeros"],
            in_features=state["input_scale"].numel(), group_size=group_size,
            use_cuda_kernel=use_cuda_kernel, **args,
        )
    if mode in ("w8a8", "fp8"):
        if state["qweight"].dtype != _eight_dtype(mode):
            raise TypeError("qweight 存储类型与量化模式不一致")
        return _EightBitLinear(state["qweight"], state["scales"], **args)
    raise ValueError(f"未知量化模式 {mode!r}")
