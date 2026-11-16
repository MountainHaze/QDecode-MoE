"""编译一次后分进程运行解码算子的数值对照和四类 Compute Sanitizer 检查。"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from qdecode.cuda_ext import gemv, load_extension

TOOLS = ("memcheck", "initcheck", "synccheck", "racecheck")

# M、N、K、量化组宽、激活起始偏移（以 FP16 元素计）。
# 将七个完整分组、残缺分组、最后一字补位、跨组字、地址非对齐分开测试。
CASES = (
    (1, 1, 1, 128, 0),
    (1, 7, 17, 7, 0),
    (1, 33, 896, 128, 0),
    (2, 128, 896, 128, 0),
    (1, 31, 888, 128, 0),
    (3, 9, 897, 128, 0),
    (2, 67, 1024, 128, 1),
    (8, 64, 384, 64, 0),
    (1, 512, 5120, 128, 0),
    (1, 129, 768, 128, 0),
)


def make_case(index: int, device: str = "cuda"):
    """在 CPU 独立生成参考值，不依赖 Runtime 的打包与解包实现。"""
    m, n, k, group, offset = CASES[index]
    gen = torch.Generator(device="cpu").manual_seed(2026 + index)
    words = (k + 7) // 8
    groups = (k + group - 1) // group
    a = (torch.randn(m * k + offset, generator=gen) * 0.1).half()
    scales = (torch.rand(n, groups, generator=gen) * 0.01 + 0.01).half()
    zeros = torch.randint(16, (n, groups), generator=gen, dtype=torch.uint8)
    values = torch.randint(16, (n, words * 8), generator=gen, dtype=torch.int32)
    # 尾部故意填非零值，避免测试意外依赖权重补零。
    values[:, k:] = 15
    shifts = 4 * torch.arange(8, dtype=torch.int64)
    packed = (values.view(n, words, 8).long() << shifts).sum(-1).int()
    g = torch.arange(k) // group
    weights = (values[:, :k].float() - zeros[:, g].float()) * scales[:, g].float()
    expected = (a[offset:].view(m, k).float() @ weights.T).half()
    # 偏移要在复制后施加，否则 to(device) 会自动重新分配对齐内存。
    x = a.to(device)[offset:].view(m, k)
    args = (x, packed.to(device), scales.to(device), zeros.to(device), group)
    return args, expected


@torch.inference_mode()
def compare(index: int) -> dict:
    args, expected = make_case(index)
    actual = gemv(*args).cpu()  # 复制到 CPU 也会暴露异步执行错误。
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
    m, n, k, group, offset = CASES[index]
    return {
        "m": m, "n": n, "k": k, "group_size": group, "offset": offset,
        "max_abs": (actual.float() - expected.float()).abs().max().item(),
    }


def run_numeric(report: Path) -> None:
    # 在真正执行测试的子进程中采集设备信息，避免把不同主机的结果混为一谈。
    rows = [compare(i) for i in range(len(CASES))]
    result = {
        "gpu": torch.cuda.get_device_name(),
        "sm": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", "auto"),
        "reference": "CPU FP32 matmul rounded to FP16",
        "atol": 1e-3, "rtol": 2e-3,
        "cases": rows,
        "max_abs": max(row["max_abs"] for row in rows),
    }
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} cases, max_abs={result['max_abs']}")


def save_status(out: Path, status: dict[str, int | None]) -> None:
    """原子替换清单，报告读取方不会读到只写了一半的 JSON 文件。"""
    pending = out / ".run_status.pending"
    pending.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    pending.replace(out / "run_status.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", choices=("all", "numeric", *TOOLS), default="all")
    parser.add_argument("--out", type=Path, default=Path("reports/cuda"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_numeric(args.worker)
        return
    tools = TOOLS if args.tool == "all" else (args.tool,)
    args.out.mkdir(parents=True, exist_ok=True)
    status: dict[str, int | None] = {name: None for name in tools}
    save_status(args.out, status)
    for name in tools:
        (args.out / f"{name}.json").unlink(missing_ok=True)
        (args.out / f".{name}.pending").unlink(missing_ok=True)
    if not torch.cuda.is_available():
        parser.error("当前进程没有可用的 CUDA 设备")
    sanitizer = shutil.which("compute-sanitizer.exe" if os.name == "nt" else "compute-sanitizer")
    if args.tool != "numeric" and not sanitizer:
        parser.error("未找到 compute-sanitizer，请检查 CUDA Toolkit 和 PATH")
    load_extension()  # 在插桩前预热构建缓存。
    failures = []
    for name in tools:
        report = args.out / f"{name}.json"
        # 子进程可能先写出对照结果，等到 CUDA 上下文销毁时工具才报告错误。
        # 只有最外层进程成功退出后，数值结果才可对报告读取方可见。
        pending = args.out / f".{name}.pending"
        cmd = [sys.executable, "-m", "scripts.sanitize", "--worker", str(pending)]
        if name != "numeric":
            # 不依赖模板内核的修饰名做过滤，避免工具漏掉全部目标内核后报告成功。
            cmd = [sanitizer, "--tool", name, "--error-exitcode", "86", *cmd]
        log = args.out / f"{name}.log"
        with log.open("w", encoding="utf-8") as file:
            try:
                rc = subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT, check=False).returncode
            except OSError as exc:
                print(exc, file=file)
                rc = 127
            if rc == 0 and not pending.is_file():
                print("Missing numeric report", file=file)
                rc = 87
        if rc == 0:
            pending.replace(report)
        else:
            pending.unlink(missing_ok=True)
            failures.append(name)
        status[name] = rc
        save_status(args.out, status)
        print(f"{name}: status={rc}, log={log}", flush=True)
    if failures:
        raise SystemExit("请检查失败项的日志：" + ", ".join(failures))


if __name__ == "__main__":
    main()
