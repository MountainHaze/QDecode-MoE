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
    policy = trial.get("w4_dispatch") or {}
    result = [
        "# 量化推理对照报告", "",
        f"两次记录分别采于 {base['timestamp_utc']} 和 {trial['timestamp_utc']}。",
        f"设备为 {names}。使用 PyTorch {trial['torch']}，CUDA {trial['cuda']}，TP={trial['tp']}。",
        f"模型目录为 {base['origin_name']}。注意力后端为 {base['backend']}。",
        f"W4 调度策略为 {policy.get('mode', 'legacy' if trial['native'] else 'torch')}，"
        f"调优表包含 {policy.get('entries', 0)} 种形状。",
        f"量化模型中启用单 token Q/K/V 图的层数为 {trial.get('qkv_graph_layers', 0)}。",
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
    elif not (directory / "moe_check.json").exists():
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


def moe_results(folder, tp):
    """只比较同一个稀疏模型的布局，拒绝把 32B 稠密结果合并到本节。"""
    ep = read(folder / "quant_ep.json")
    ep_base = read(folder / "float_ep.json")
    if (tp["config"]["model_type"] != "qwen3_moe" or tp["tp"] != 2 or
            tp["expert_layout"] != "tp" or ep["expert_layout"] != "ep"):
        raise ValueError("缺少配对的稀疏模型 TP=2、EP=2 日志")
    if tp.get("w4_dispatch") != ep.get("w4_dispatch"):
        raise ValueError("TP 与 EP 对照必须使用相同的 W4 策略和调优表")
    if tp.get("qkv_graph_layers", 0) != ep.get("qkv_graph_layers", 0):
        raise ValueError("TP 与 EP 对照需要相同的 Q/K/V 图设置")
    for field in ("config", "prompt_sha256", "output_tokens", "repeats", "tp", "hardware",
                  "backend", "softcap", "prefill_chunk", "mode", "calibration", "native",
                  "weights_bytes", "origin_name", "origin_bytes", "torch", "cuda",
                  "warmup", "residual_dtype", "group_size"):
        if tp[field] != ep[field]:
            raise ValueError(f"两种布局的 {field} 不一致")
    pair = compare(ep_base, ep)
    a, pa = metrics(tp)
    b, pb = metrics(ep)
    check = read(folder / "moe_check.json")
    if not check.get("passed") or not check["routing_equal"] or not check["packed_equal"]:
        raise ValueError("小模型的布局检查缺失或未通过")
    if check["layouts"]["tp"]["down_k"] != 384 or check["layouts"]["ep"]["down_k"] != 768:
        raise ValueError("验收布局没有覆盖 K=384 和 K=768")
    evidence = read(folder / "weights" / "expert-coverage.json")
    cfg = tp["config"]
    rows = math.prod(tp["calibration"]["shape"])
    expected = {str(i) for i in range(cfg["num_experts"])}
    for layer in range(cfg["num_hidden_layers"]):
        experts = evidence[str(layer)]["experts"]
        if set(experts) != expected or any(e["statistics_rows"] != rows or
                                          e["down_statistics_rows"] != rows
                                          for e in experts.values()):
            raise ValueError(f"第 {layer} 层专家校准覆盖不足")
    lines = ["", "## MoE 权重布局对照", "",
             f"已检查 {cfg['num_hidden_layers']} 层，每层 {len(expected)} 个专家。"
             f"每个专家的门控输入与 down 投影均覆盖 {rows} 行统计。",
             f"独立布局用例的最大绝对误差为 {check['max_abs']}。"
             "该误差来自小型随机对照，不衡量 30B 模型的任务精度。", "",
             "| 量化布局 | 本地 down 宽度 | 吞吐中位数 tok/s | 各 rank 显存峰值 GiB |",
             "|---|---:|---:|---|"]
    for label, width, rates, peaks in [("TP=2", 384, a, pa), ("EP=2", 768, b, pb)]:
        line = " / ".join(f"{v:.3f}" for v in peaks)
        lines.append(f"| {label} | {width} | {statistics.median(rates):.3f} | {line} |")
    same = all(x["ranks"][0]["output_hash"] == y["ranks"][0]["output_hash"]
               for x, y in zip(tp["trials"], ep["trials"]))
    lines += ["", f"两种布局输出 token 摘要是否逐轮相同：{same}。",
              "", "## EP 布局下的浮点和量化对照", ""]
    return lines + [s.replace("## 原始吞吐", "### EP 原始吞吐") for s in pair[2:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    trial = read(folder / "quant.json")
    result = compare(read(folder / "float.json"), trial)
    if trial.get("config", {}).get("model_type") == "qwen3_moe" and (folder / "quant_ep.json").exists():
        result += moe_results(folder, trial)
    result += checks(folder)
    target = folder / "report.md"
    target.write_text("\n".join(result) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
