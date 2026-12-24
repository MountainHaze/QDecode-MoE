"""按本卡实际投影形状离线选择 W4A16 算子。仅显式调用本模块才会计时。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median

import torch

from qdecode.cuda_ext import load_extension
from qdecode.cuda_graph import W4ProjectionGraph
from qdecode.dispatch import KERNELS, SCHEMA, W4Dispatch, environment, fastest
from qdecode.quant import W4Linear


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return value


def projection(raw):
    try:
        n, k = raw.lower().split("x")
        return positive(n), positive(k)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("按本卡输出宽度x输入宽度指定，例如 2048x384") from exc


def synthetic_layer(n, k, group_size, dtype, device, rng):
    # 直接生成打包字，避免先为大矩阵分配一整份浮点权重。尾字的补位由算子屏蔽。
    options = {"generator": rng, "device": device}
    packed = torch.randint(
        -(1 << 31), 1 << 31, (n, (k + 7) // 8), dtype=torch.int32, **options
    )
    dims = (n, (k + group_size - 1) // group_size)
    zeros = torch.randint(0, 16, dims, dtype=torch.uint8, **options)
    # 随 K 调整尺度，让不同投影的输出量级接近，便于比较三条路径的舍入误差。
    scales = ((torch.rand(dims, **options) + 0.5) / (6 * math.sqrt(k))).to(dtype)
    return W4Linear.from_packed(
        packed, scales, zeros, in_features=k, group_size=group_size, use_cuda_kernel=True
    )


def measure(op, x, warmup, repeats):
    """用当前流上的事件记录一次完整投影。剔除 JIT、首次分配及图捕获。"""
    for _ in range(warmup):
        op(x)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # 先创建底层事件句柄，避免首次初始化的开销算入第一个样本。
    start.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(repeats):
        start.record()
        op(x)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    if not all(math.isfinite(t) and t > 0 for t in samples):
        raise RuntimeError("CUDA 事件计时无效，取消生成调优表")
    return samples


def compare(name, actual, expected):
    # 归一化合成输入的容差。GEMV 在 FP32 中反量化，WMMA 在相乘前舍入为激活精度。
    atol, rtol = (0.005, 0.01) if expected.dtype == torch.float16 else (0.04, 0.04)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise RuntimeError(f"{name} 的输出形状或类型错误")
    delta = (actual.float() - expected.float()).abs()
    if not (delta <= atol + rtol * expected.float().abs()).all().item():
        raise RuntimeError(f"{name} 超出容差，最大绝对误差 {delta.max().item()}")
    return delta.max().item()


def tune_shape(layer, x, args):
    m, k = x.shape
    n = layer.out_features
    layer.dispatch = W4Dispatch("torch")
    reference = layer(x)
    samples, errors = {}, {}
    for kernel in KERNELS:
        layer.dispatch = W4Dispatch(kernel)
        errors[kernel] = compare(kernel, layer(x), reference)
        samples[kernel] = measure(layer, x, args.warmup, args.repeats)

    times = {name: median(values) for name, values in samples.items()}
    winner = fastest(times)
    row = {
        "m": m, "n": n, "k": k, "group_size": layer.group_size, "dtype": args.dtype,
        "validated": True, "max_abs": errors, "samples_ms": samples,
        "median_ms": times, "winner": winner,
    }
    if args.graph:
        # 只对胜出策略捕获。换一份输入检查静态缓冲是否更新，重放时间不参与选核。
        layer.dispatch = W4Dispatch(winner)
        graph = W4ProjectionGraph(layer, x, warmup=args.warmup)
        other = -x
        error = compare("graph", graph(other), layer(other))
        replay = measure(graph, x, args.warmup, args.repeats)
        row["graph"] = {"max_abs": error, "samples_ms": replay, "median_ms": median(replay)}
    print(f"{args.dtype} M={m} N={n} K={k}  {winner}  {times[winner]:.6f} ms", flush=True)
    return row


@torch.inference_mode()
def tune(args, device):
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("三种候选的对比需要 SM80 或以上 GPU")
    load_extension()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    records = []
    # Qwen3 MoE 的 down 在 TP=2 时 K=384，在 EP=2 时 K=768。
    shapes = args.projection or [(2048, 384), (2048, 768)]
    for n, k in dict.fromkeys(shapes):
        layer = synthetic_layer(n, k, args.group_size, dtype, device, rng)
        for m in dict.fromkeys(args.rows):
            x = torch.randn((m, k), dtype=dtype, device=device, generator=rng)
            records.append(tune_shape(layer, x, args))
        del layer
    return {
        "schema": SCHEMA, "environment": environment(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "synthetic_w4_projection_cuda_events", "seed": args.seed,
        "warmup": args.warmup, "repeats": args.repeats, "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新建 JSON 表，拒绝覆盖已有文件")
    parser.add_argument("--rows", type=positive, nargs="+", default=[1, 4, 8, 9, 16, 32, 64])
    parser.add_argument("--projection", type=projection, action="append", metavar="NxK",
                        help="可重复使用，默认 2048x384 和 2048x768")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--group-size", type=positive, default=128)
    parser.add_argument("--device", type=int, default=0, help="容器内的单个 CUDA 设备编号")
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--repeats", type=positive, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph", action="store_true", help="附加最优内核的投影图重放计时")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("输出文件已存在，请指定新路径")
    if not 0 <= args.device < torch.cuda.device_count():
        parser.error("指定的 CUDA 设备不可见")
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device):
        payload = tune(args, device)
    # 全部形状完成后再写文件，异常或非有限数据不能留下看似完整的调优结果。
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        out.write(text + "\n")


if __name__ == "__main__":
    main()
