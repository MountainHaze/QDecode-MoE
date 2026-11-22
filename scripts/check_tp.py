"""单节点双进程，比较同一份随机 Qwen2 量化存档的 TP=1 与 TP=2 输出。"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from qdecode.calibrate import export_model
from qdecode.config import ModelConfig
from qdecode.model import Decoder, KVCache
from qdecode.parallel import Parallel, session
from qdecode.weights import load_model

SEED = 202611
PROMPT = [1, 37, 12, 80, 9]
# TP=2 时 O 的输入宽度为 128，down 的输入宽度为 896，后者覆盖 7 个完整量化组。
CFG = ModelConfig(
    vocab_size=127, hidden_size=256, intermediate_size=1792, num_hidden_layers=2,
    num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=64,
)


def export_fixture(root: Path, device: str):
    """单进程写入浮点模型，再走与实际模型相同的校准和存档流程。"""
    CFG.check(2)
    source = root / "float"
    source.mkdir()
    torch.manual_seed(SEED)
    model = Decoder(CFG).eval()
    tensors = {
        (key if key.startswith("lm_head.") else f"model.{key}"): value
        for key, value in model.state_dict().items()
    }
    save_file(tensors, str(source / "model.safetensors"))
    (source / "config.json").write_text(json.dumps(asdict(CFG)), encoding="utf-8")
    ids = torch.randint(0, CFG.vocab_size, (2, 16))
    export_model(source, root / "packed", ids, mode="w4a16", device=device,
                 group_size=128, rows=32, backend="torch")


def prepare(root: str, device: str):
    # 导出器只允许单进程。在独立进程中移除 torchrun 变量，保持现有进程组原样。
    env = os.environ.copy()
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
                "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
        env.pop(key, None)
    subprocess.run(
        [sys.executable, "-m", "scripts.check_tp", "--export-fixture", root, "--device", device],
        env=env, check=True,
    )


@torch.no_grad()
def decode(model, device, steps):
    # 分别贪心解码，禁止广播参考 token。仅在各 rank 独立做出决定后进行比对。
    ids = torch.tensor([PROMPT], device=device)
    cache = KVCache(len(PROMPT) + steps)
    outputs, tokens = [], []
    for _ in range(steps):
        scores = model(ids, cache, last_only=False)
        outputs.append(scores[0])
        ids = scores[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(ids)
        if model.tp.size > 1:
            choices = [torch.empty_like(ids) for _ in range(model.tp.size)]
            dist.all_gather(choices, ids)
            if not all(torch.equal(choices[0], other) for other in choices[1:]):
                # 所有进程在同一步退出，避免把不同前缀的隐藏状态混在一起归约。
                break
    return torch.cat(outputs).contiguous(), torch.cat(tokens, dim=1).flatten()


def collect(tensor, size):
    parts = [torch.empty_like(tensor) for _ in range(size)]
    dist.all_gather(parts, tensor)
    return parts


def compare(root, tp, device, steps, native):
    path = root / "packed"
    model, weights = load_model(path, device, tp, native=native, backend="torch")
    if weights.mode != "w4a16" or weights.group_size != 128:
        raise ValueError("需要分组宽度为 128 的 W4A16 存档")
    if tp.rank == 0:
        baseline, _ = load_model(path, device, Parallel(), native=native, backend="torch")
        ref, ref_ids = decode(baseline, device, steps)
    logits, ids = decode(model, device, steps)
    scores = collect(logits, tp.size)
    sequences = [v.tolist() for v in collect(ids, tp.size)]
    devices = tp.gather(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    if tp.rank != 0:
        return None
    # rank 间提前发生分歧时，保留截至第一处分歧的可比前缀。
    ref = ref[:logits.shape[0]]
    atol, rtol = (5e-3, 5e-3) if device.type == "cuda" else (2e-5, 2e-5)
    finite = all(torch.isfinite(v).all().item() for v in [ref, *scores])
    passed_logits = finite and all(torch.allclose(v, ref, atol=atol, rtol=rtol) for v in scores)
    max_abs = max((v - ref).abs().max().item() for v in scores) if finite else None
    same_ranks = sequences[0] == sequences[1]
    match_reference = all(sequence == ref_ids.tolist() for sequence in sequences)
    return {
        "passed": passed_logits and same_ranks and match_reference,
        "backend": dist.get_backend(), "world_size": tp.size, "devices": devices,
        "native": native, "dtype": weights.meta["dtype"], "group_size": weights.group_size,
        "fixture": "random_qwen2", "config": asdict(CFG), "seed": SEED,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "prompt": PROMPT, "steps": steps, "completed_steps": len(sequences[0]),
        "logits_shape": list(ref.shape), "max_abs": max_abs, "finite": finite,
        "atol": atol, "rtol": rtol, "logits_close": passed_logits,
        "tokens_equal": same_ranks, "matches_tp1": match_reference,
        "tp1_tokens": ref_ids.tolist(), "tp2_tokens": sequences,
    }


def write_report(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name("." + path.name + ".pending")
    stage.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--native", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("reports/tp_check.json"))
    parser.add_argument("--export-fixture", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.export_fixture:
        export_fixture(args.export_fixture, args.device)
        return
    if any(int(os.environ.get(key, "0")) != 2 for key in ("LOCAL_WORLD_SIZE", "WORLD_SIZE")):
        parser.error("请使用 torchrun --standalone --nproc-per-node=2 -m scripts.check_tp")
    if not 1 <= args.steps <= CFG.max_position_embeddings - len(PROMPT):
        parser.error("生成步数超出模型上下文")
    native = args.device == "cuda" if args.native is None else args.native
    if native and args.device != "cuda":
        parser.error("CPU 路径不支持 --native")
    if int(os.environ["RANK"]) == 0:
        write_report(args.out, {"passed": False, "status": "incomplete"})
    with session(args.device) as (tp, device):
        temporary = (
            tempfile.TemporaryDirectory(prefix="qdecode-tp-") if tp.rank == 0 else nullcontext()
        )
        with temporary as root:
            if tp.rank == 0:
                prepare(root, args.device)
            shared = Path(tp.gather(root)[0])
            result = compare(shared, tp, device, args.steps, native)
            if tp.rank == 0:
                write_report(args.out, result)
                print(f"TP check: passed={result['passed']}, report={args.out}", flush=True)
            success = tp.gather(result["passed"] if tp.rank == 0 else None)[0]
            if not success:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
