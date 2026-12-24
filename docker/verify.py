"""Compose 验收入口。只组织挂载路径、语料和实验目录，硬件及模型检查由原脚本执行。"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def prepare(profile, model, text_file, run_id, *, artifacts=Path("/artifacts"),
            calibration=Path("/calibration")):
    """为一次验收生成独立目录。显式指定的语料无效时禁止静默换成代理数据。"""
    if profile not in {"rtx5060", "h200x2", "h200x2-moe"}:
        raise ValueError("请通过 Compose 选择 rtx5060、h200x2 或 h200x2-moe")
    cfg = json.loads((ROOT / "configs" / f"{profile}.json").read_text(encoding="utf-8"))
    if not (model / "config.json").is_file():
        raise FileNotFoundError(f"找不到 {model}/config.json，请检查本地模型目录及挂载")
    if text_file:
        text = (calibration / text_file).resolve()
        if Path(text_file).is_absolute() or not text.is_relative_to(calibration.resolve()):
            raise ValueError("QDECODE_CALIBRATION_FILE 必须是校准目录内的相对路径")
        if not text.is_file():
            raise FileNotFoundError(f"找不到指定的校准文本 {text}")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id):
        raise ValueError("实验名须以英文字母或数字开头，最多 96 个字符，可包含点、减号和下划线")
    # 预留名称，避免并发作业复用同一目录。中断时保留已有日志。
    run = artifacts / profile / run_id
    run.mkdir(parents=True, exist_ok=False)
    print(f"本次结果目录 {run / 'results'}", flush=True)
    if not text_file:
        text = run / "proxy.txt"
        tokens = cfg["samples"] * cfg["length"]
        print(f"使用本地编程代理语料，目标 {tokens} 个 token", flush=True)
        subprocess.run(
            [sys.executable, "-m", "scripts.make_proxy", "--model", str(model),
             "--tokens", str(tokens), "--out", str(text)],
            cwd=ROOT, check=True,
        )

    # scripts.acceptance 在双卡档位自行启动分布式子进程，外层不能再套 torchrun。
    cmd = [sys.executable, "-m", "scripts.acceptance", "--profile", profile,
           "--model", str(model), "--text", str(text), "--out", str(run / "results")]
    if profile == "h200x2-moe":
        cmd.append("--chat")
    return cmd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w4-kernel", choices=("auto", "legacy", "gemv", "gemm", "torch"),
                        default="auto", help="选择量化投影策略")
    parser.add_argument("--w4-table", type=Path, help="容器内的调优表路径")
    parser.add_argument("--qkv-graph", action="store_true", help="量化模型启用单 token Q/K/V 图")
    args = parser.parse_args()
    if args.w4_table is not None:
        if args.w4_kernel != "auto" or not args.w4_table.is_file():
            parser.error("请为 auto 模式指定已有调优表")
        args.w4_table = args.w4_table.resolve()
    os.chdir(ROOT)
    command = prepare(
        os.environ["QDECODE_PROFILE"], Path(os.environ["QDECODE_MODEL"]),
        os.getenv("QDECODE_CALIBRATION_FILE", ""), os.getenv("QDECODE_RUN_ID", ""),
    )
    command.extend(["--w4-kernel", args.w4_kernel])
    if args.qkv_graph:
        command.append("--qkv-graph")
    if args.w4_table is not None:
        command.extend(["--w4-table", str(args.w4_table)])
    os.execv(sys.executable, command)
