"""本地模型入口。禁止自动下载模型或执行仓库自定义代码。"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .dispatch import MODES
from .generation import benchmark, generate
from .parallel import session
from .weights import load_model


def _parser():
    parser = argparse.ArgumentParser(prog="qdecode", description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("build", help="仅构建当前环境的 W4A16 扩展")
    for name in ("quantize", "generate", "bench"):
        p = commands.add_parser(name)
        p.add_argument("--model", type=Path, default=os.getenv("QDECODE_MODEL"))
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        p.add_argument("--arch", help="如 9.0 或 12.0，默认沿用 TORCH_CUDA_ARCH_LIST")
        p.add_argument("--cache-dir", type=Path, help="PyTorch 扩展构建缓存")
        p.add_argument("--backend", choices=("auto", "torch", "sdpa", "flash", "flash2", "flash4"),
                       default="auto")
        if name == "quantize":
            p.add_argument("--mode", choices=("w4a16", "w8a8", "fp8"), default="w4a16")
            p.add_argument("--text", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--samples", type=int, default=128)
            p.add_argument("--length", type=int, default=512)
            p.add_argument("--batch-size", type=int, default=1)
            p.add_argument("--rows", type=int, default=256)
            p.add_argument("--chunk-rows", type=int, default=256,
                           help="MoE 全专家统计每次处理的行数，不改变总覆盖量")
            p.add_argument("--group-size", type=int, default=128)
            continue
        p.add_argument("--native", action="store_true", help="启用 W4A16 GEMV/GEMM 调度")
        p.add_argument("--w4-kernel", choices=MODES, default="auto",
                       help="自动选核、旧版阈值策略或指定单一实现，需配合 --native")
        p.add_argument("--w4-table", type=Path, help="scripts.tune_w4 生成的本机离线调优表")
        p.add_argument("--qkv-graph", action="store_true",
                       help="为每层单 token 的 W4 Q/K/V 投影捕获 CUDA Graph，需配合 --native")
        p.add_argument("--softcap", type=float)
        p.add_argument("--expert-layout", choices=("tp", "ep"), default="tp",
                       help="MoE 专家按中间维或专家编号切分，注意力始终使用 TP")
        p.add_argument("--tokens", type=int, default=64)
        p.add_argument("--chunk", type=int, default=512)
        p.add_argument("--chat", action="store_true", help="使用本地指令模型的对话模板")
        p.add_argument("--prompt", default="用中文解释张量并行中的 all-reduce。")
        if name == "generate":
            p.add_argument("--interactive", action="store_true")
        else:
            p.add_argument("--warmup", type=int, default=1)
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--out", type=Path, required=True)
    return parser


def _ids(tok, prompt, chat, device):
    if chat:
        prompt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("编码后的输入为空")
    return torch.tensor([ids], dtype=torch.long, device=device)


def _interactive(tp):
    # torchrun 的非主进程没有交互式 stdin，只允许全局 rank 0 读键盘。
    while True:
        prompt = [None]
        if tp.rank == 0:
            try:
                prompt[0] = input("输入问题，/quit 退出 > ").strip()
            except (EOFError, KeyboardInterrupt):
                prompt[0] = "/quit"
        if tp.size > 1:
            dist.broadcast_object_list(prompt, src=0)
        if prompt[0] == "/quit":
            return
        if prompt[0]:
            yield prompt[0]


def main(argv=None):
    parser = _parser()
    a = parser.parse_args(argv)
    if a.cmd == "build":
        from .cuda_ext import load_extension
        load_extension()
        return
    if not a.model or not a.model.is_dir():
        parser.error("请指定有效的 --model 本地目录或设置 QDECODE_MODEL")
    if a.arch:
        os.environ["TORCH_CUDA_ARCH_LIST"] = a.arch
    if a.cache_dir:
        os.environ["TORCH_EXTENSIONS_DIR"] = str(a.cache_dir.resolve())

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    if a.cmd == "quantize":
        from .calibrate import calibration_tokens, export_model
        ids = calibration_tokens(tok, a.text, a.samples, a.length)
        export_model(a.model, a.out, ids, mode=a.mode, group_size=a.group_size,
                     device=a.device, batch_size=a.batch_size, rows=a.rows, backend=a.backend,
                     chunk_rows=a.chunk_rows)
        return
    if a.cmd == "bench" and a.out.exists():
        parser.error("基准日志已存在，请指定新的 --out")
    if a.qkv_graph and not a.native:
        parser.error("--qkv-graph 需要 --native 和 CUDA 上的 W4A16 模型")
    with session(a.device) as (tp, device):
        model, source = load_model(a.model, device, tp, backend=a.backend,
                                   softcap=a.softcap, native=a.native, expert_layout=a.expert_layout,
                                   w4_kernel=a.w4_kernel, w4_table=a.w4_table)
        if a.native and tp.size > 1:
            policies = tp.gather((model.w4_dispatch.describe(), a.qkv_graph))
            if any(item != policies[0] for item in policies[1:]):
                raise ValueError("各 rank 的 W4 调度策略或调优表不一致")
        if a.native and a.w4_kernel != "torch":
            from .cuda_ext import load_extension
            load_extension()
        if a.qkv_graph:
            from .cuda_graph import capture_qkv
            capture_qkv(model)
        if a.cmd == "bench":
            ids = _ids(tok, a.prompt, a.chat, device)
            result = benchmark(model, source, ids, count=a.tokens, repeats=a.repeats,
                               warmup=a.warmup, prefill_chunk=a.chunk, native=a.native)
            if tp.rank == 0:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with a.out.open("x", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                print(f"{source.mode} | TP={tp.size} | {result['median_tok_s']:.3f} tok/s | {a.out}")
            return

        for prompt in (_interactive(tp) if a.interactive else [a.prompt]):
            ids = _ids(tok, prompt, a.chat, device)
            tp.check_tokens(ids)
            stop = () if tok.eos_token_id is None else (tok.eos_token_id,)
            ans = generate(model, ids, a.tokens, eos_ids=stop, prefill_chunk=a.chunk)
            tp.check_tokens(ans)
            if tp.rank == 0:
                print(tok.decode(ans[0].tolist(), skip_special_tokens=True), flush=True)


if __name__ == "__main__":
    main()
