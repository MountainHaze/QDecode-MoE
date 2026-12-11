"""只从落盘的基准记录生成报告。未执行的检查单独标注，无法对齐的两次测量拒绝比较。"""

import argparse
import json
import math
import statistics
from pathlib import Path

GIB = 1024 ** 3
TOOLS = ("memcheck", "initcheck", "synccheck", "racecheck")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(data):
    rows = data["trials"]
    if not rows or len(rows) != data["repeats"] or min(data["weights_bytes"], data["output_tokens"]) <= 0:
        raise ValueError("基准数据不完整")
    peaks = [0] * data["tp"]
    rates = []
    for run in rows:
        ranks = run["ranks"]
        if sorted(r["rank"] for r in ranks) != list(range(data["tp"])):
            raise ValueError("每次测量必须包含每个 rank 的一条记录")
        if len({r["output_hash"] for r in ranks}) != 1:
            raise ValueError("某次解码的各 rank token 不一致")
        for r in ranks:
            if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
                raise ValueError("计时无效")
            peaks[r["rank"]] = max(peaks[r["rank"]], r["peak_allocated"] or 0)
        rates.append(data["output_tokens"] / max(r["seconds"] for r in ranks))
    return rates, [x / GIB for x in peaks]


def compare(base, trial):
    if base["mode"] != "float" or trial["mode"] not in ("w4a16", "w8a8", "fp8"):
        raise ValueError("需要浮点基线及量化模型的测量数据")
    for field in ("config", "prompt_sha256", "prompt_tokens", "output_tokens", "repeats", "warmup",
                  "tp", "hardware", "backend", "softcap", "prefill_chunk", "origin_bytes",
                  "origin_name", "torch", "cuda", "schema"):
        if base[field] != trial[field]:
            raise ValueError(f"两组测量的 {field} 不一致，拒绝计算增幅")
    if base.get("expert_layout", "dense") != trial.get("expert_layout", "dense"):
        raise ValueError("浮点和量化的专家布局不同，不应归因于量化")
    if base.get("residual_dtype") != trial.get("residual_dtype"):
        raise ValueError("浮点与量化的残差数据类型不同")
    a, ap = metrics(base)
    b, bp = metrics(trial)

    def line(title, u, v):
        return f"| {title} | {u:.3f} | {v:.3f} | {(v / u - 1) * 100:+.2f}% |"

    names = "、".join(x["name"] for x in base["hardware"])
    result = [
        "# 量化推理对照报告", "",
        f"两次记录分别采于 {base['timestamp_utc']} 和 {trial['timestamp_utc']}。",
        f"设备为 {names}。使用 PyTorch {trial['torch']}，CUDA {trial['cuda']}，TP={trial['tp']}。",
        f"模型目录为 {base['origin_name']}。注意力后端为 {base['backend']}，原生 W4 解码为 {trial['native']}。",
        f"专家布局为 {base.get('expert_layout', 'dense')}，残差精度为 {base.get('residual_dtype', '未记录')}。",
        f"输入 {base['prompt_tokens']} 个 token，每次固定输出 {base['output_tokens']} 个 token，"
        f"预热 {base['warmup']} 次，正式测量 {base['repeats']} 次。",
        f"校准样本形状为 {(trial.get('calibration') or {}).get('shape', '未提供')}。",
        "", f"| 指标 | 浮点 | {trial['mode'].upper()} | 相对变化 |", "|---|---:|---:|---:|",
        line("权重分片总大小（GiB）", base["weights_bytes"] / GIB, trial["weights_bytes"] / GIB),
        line("端到端吞吐中位数（tok/s）", statistics.median(a), statistics.median(b)),
    ]
    for i, (pa, pb) in enumerate(zip(ap, bp)):
        if pa and pb:
            result.append(line(f"rank {i} 显存峰值（GiB）", pa, pb))
    result += ["", "吞吐计时从预填充开始，含首个 token 和后续解码。每轮取最慢 rank 的耗时。"
               "显存为 PyTorch 分配器记录的活动张量峰值，包含权重与 KV 缓存，不涵盖驱动保留空间。",
               "", "## 原始吞吐", "", "| 轮次 | 浮点 tok/s | 量化 tok/s |", "|---|---:|---:|"]
    for i, (u, v) in enumerate(zip(a, b), 1):
        result.append(f"| {i} | {u:.3f} | {v:.3f} |")
    result += ["", "每次生成的跨卡 token 摘要一致。" if base["tp"] > 1 else "单进程测量不涉及跨卡比较。",
               "跨卡一致性只比较同一模型各 rank 的输出，不代表量化模型与浮点模型文本一致。"]
    return result


def checks(directory):
    output = ["", "## 扩展与并行检查", ""]
    tp_file = directory / "tp_check.json"
    if tp_file.exists():
        t = read(tp_file)
        if t.get("status") == "incomplete":
            output.append("- 小模型 TP 对照未完成。")
        else:
            output.append(f"- 小模型 TP 对照结果为 {t['passed']}，最大绝对误差为 {t['max_abs']}，"
                          f"跨卡 token 一致为 {t['tokens_equal']}。")
    else:
        output.append("- 暂无小模型 TP 对照记录。")
    cuda = directory / "cuda"
    status = read(cuda / "run_status.json") if (cuda / "run_status.json").is_file() else {}
    for tool in TOOLS:
        code = status.get(tool)
        if code is None:
            desc = "暂无完整记录"
        elif code != 0:
            desc = f"失败，退出码 {code}"
        elif not all((cuda / (tool + ext)).is_file() for ext in (".json", ".log")):
            desc = "缺少原始日志或数值文件"
        else:
            record = read(cuda / (tool + ".json"))
            desc = (f"进程退出码为 0，{len(record['cases'])} 组输入最大绝对误差为 "
                    f"{record['max_abs']:.8g}。[原始日志](cuda/{tool}.log)")
        output.append(f"- {tool}　{desc}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    result = compare(read(folder / "float.json"), read(folder / "quant.json"))
    result += checks(folder)
    target = folder / "report.md"
    target.write_text("\n".join(result) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
