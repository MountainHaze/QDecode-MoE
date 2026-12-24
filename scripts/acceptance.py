"""不同硬件档位的完整验收入口。环境不符时在创建报告目录前终止。"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from qdecode.dispatch import MODES, W4Dispatch
from qdecode.weights import Weights

ROOT = Path(__file__).resolve().parents[1]


def capture(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def preflight(profile, model):
    if not torch.cuda.is_available() or torch.cuda.device_count() < profile["tp"]:
        raise RuntimeError("可见 CUDA 设备不足，请检查 CUDA_VISIBLE_DEVICES")
    cards = []
    for rank in range(profile["tp"]):
        name = torch.cuda.get_device_name(rank)
        sm = list(torch.cuda.get_device_capability(rank))
        if profile["device_keyword"] not in name or sm != profile["capability"]:
            raise RuntimeError(f"设备 {rank} 为 {name}，与所选硬件配置不符")
        cards.append(name)
    if profile["tp"] == 2 and not torch.distributed.is_nccl_available():
        raise RuntimeError("双 H200 验收需要支持 NCCL 的 Linux 版 PyTorch")
    if not shutil.which("nvcc") or not shutil.which("compute-sanitizer"):
        raise RuntimeError("需要带 nvcc 和 Compute Sanitizer 的完整 CUDA Toolkit")
    nvcc = capture("nvcc", "--version")
    if profile["arch"] == "12.0" and "compute_120" not in capture("nvcc", "--list-gpu-arch"):
        raise RuntimeError("当前 nvcc 无法生成 RTX 5060 所需的 compute_120 代码")
    if profile["cuda"] and (torch.version.cuda != profile["cuda"] or
                            f"release {profile['cuda']}," not in nvcc):
        raise RuntimeError("H200 验收档位要求 PyTorch cu130 和 CUDA Toolkit 13.0")
    src = Weights(model)
    if src.mode != "float":
        raise ValueError("请指定浮点模型目录")
    requested_moe = profile["model_shape"].get("model_type") == "qwen3_moe"
    if src.cfg.is_moe != requested_moe:
        raise ValueError("模型与验收档位不匹配，MoE 请使用 h200x2-moe")
    src.cfg.check(profile["tp"])
    if requested_moe:
        src.cfg.check(profile["tp"], "ep")
    for field, value in profile["model_shape"].items():
        if getattr(src.cfg, field) != value:
            raise ValueError(f"模型 {field} 与目标硬件档位的模型规格不符")
    if profile["tp"] == 1 and src.nbytes > torch.cuda.get_device_properties(0).total_memory * 0.72:
        raise ValueError("单卡对照需同时容纳浮点基线和缓存，请改用较小的 Qwen2.5 模型")
    return {"hardware": cards, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "nvcc": nvcc, "python": platform.python_version(), "platform": platform.platform(),
            "weights_bytes": src.nbytes, "profile": profile}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=["rtx5060", "h200x2", "h200x2-moe"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("auto", "sdpa", "torch", "flash2", "flash4"), default="auto")
    p.add_argument("--prompt", default="请用中文解释为什么张量并行需要集合通信，并给出一个例子。")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--w4-kernel", choices=MODES, default="auto")
    p.add_argument("--w4-table", type=Path, help="量化投影使用的本机离线调优表")
    p.add_argument("--qkv-graph", action="store_true", help="量化模型启用单 token Q/K/V 图")
    a = p.parse_args()
    if a.w4_table is not None and a.w4_kernel != "auto":
        p.error("--w4-table 只能搭配 --w4-kernel auto")
    profile = json.loads((ROOT / "configs" / (a.profile + ".json")).read_text(encoding="utf-8"))
    model, text, out = a.model.resolve(), a.text.resolve(), a.out.resolve()
    if not text.is_file():
        p.error("找不到校准文本")
    if out.exists():
        p.error("请使用新的结果目录，已有结果不会被覆盖")
    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = profile["arch"]
    env.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".cache" / a.profile))
    env["PYTHONUTF8"] = "1"
    meta = preflight(profile, model)
    native = ["--native", "--w4-kernel", a.w4_kernel]
    if a.qkv_graph:
        native.append("--qkv-graph")
    meta["qkv_graph"] = a.qkv_graph
    if a.w4_table is not None:
        # 在长时间量化之前核对调优表，保留一份副本供多进程和后续复查使用。
        table = a.w4_table.resolve()
        policy = W4Dispatch.from_file(table, torch.device("cuda", 0))
        native.extend(["--w4-table", out / "w4_table.json"])
    else:
        policy = W4Dispatch(a.w4_kernel)
    meta["w4_dispatch"] = policy.describe()
    out.mkdir(parents=True, exist_ok=False)
    if a.w4_table is not None:
        shutil.copyfile(table, out / "w4_table.json")
    (out / "environment.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def step(name, *args):
        cmd = [sys.executable, *(str(v) for v in args)]
        print(f"执行 {name}，日志写入 {out}", flush=True)
        with (out / (name + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)

    launch = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", 2] if profile["tp"] > 1 else []
    step("build", "-m", "qdecode", "build")
    step("sanitize", "-m", "scripts.sanitize", "--tool", "all", "--out", out / "cuda")
    moe = a.profile == "h200x2-moe"
    if moe:
        step("moe-check", *launch, "-m", "scripts.check_moe", "--device", "cuda",
             "--out", out / "moe_check.json")
    elif launch:
        step("tp", *launch, "-m", "scripts.check_tp", "--device", "cuda", "--out", out / "tp_check.json")
    packed = out / "weights"
    step("quantize", "-m", "qdecode", "quantize", "--model", model, "--out", packed,
         "--mode", "w4a16", "--text", text, "--samples", profile["samples"], "--rows", profile["rows"],
         "--length", profile["length"], "--group-size", profile["group_size"], "--backend", a.backend)
    common = ["--backend", a.backend, "--tokens", profile["output_tokens"], "--prompt", a.prompt,
              "--chunk", profile["prefill_chunk"]]
    if a.chat:
        common.append("--chat")
    # 对稀疏模型使用同一份存档分两种布局对照。每一组都从新进程开始。
    for layout in (("tp", "ep") if moe else ("tp",)):
        for label, path, extra in (("float", model, []), ("quant", packed, native)):
            stem = label if layout == "tp" else label + "_ep"
            step(stem, *launch, "-m", "qdecode", "bench", "--model", path, *common, *extra,
                 "--expert-layout", layout, "--warmup", profile["warmup"],
                 "--repeats", profile["repeats"], "--out", out / (stem + ".json"))
    step("chinese", *launch, "-m", "qdecode", "generate", "--model", packed, *common, *native)
    step("summary", "-m", "scripts.report", out)
    print(f"报告位于 {out / 'report.md'}。请核对 chinese.log 的回答质量。")


if __name__ == "__main__":
    main()
