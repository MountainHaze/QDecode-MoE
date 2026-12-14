"""双进程 W4A16 专家布局验收。用固定随机权重验证打包、路由和输出，不下载模型。"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from qdecode.config import ModelConfig
from qdecode.moe import SparseMoE
from qdecode.parallel import session
from qdecode.quant import W4Linear, _pack

SEED = 3016
GROUP = 128
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
FIELDS = ("packed", "zeros", "scales", "input_scale")
TOLERANCE = {
    torch.float32: (1e-5, 3e-5),
    torch.float16: (8e-4, 3e-3),
    torch.bfloat16: (5e-3, 2e-2),
}


def fixture_config():
    return ModelConfig(
        vocab_size=127, hidden_size=128, intermediate_size=768, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, attention_bias=False,
        model_type="qwen3_moe", moe_intermediate_size=768, num_experts=16,
        num_experts_per_tok=8, norm_topk_prob=True,
    )


def unpack(words, k):
    """将有符号 int32 转成非负整数，用整除和取余独立核对低位优先的打包顺序。"""
    if words.dtype != torch.int32 or words.shape[-1] != (k + 7) // 8:
        raise ValueError("压缩字类型或宽度错误")
    unsigned = words.long() % (1 << 32)
    divisors = 16 ** torch.arange(8, dtype=torch.long, device=words.device)
    return (unsigned.unsqueeze(-1) // divisors % 16).flatten(-2)[..., :k].byte()


def make_projection(experts, n, k, generator, dtype):
    # 保存独立的原始码值作基准。真实推理模块只取得压缩字和量化参数。
    codes = torch.randint(16, (experts, n, k), generator=generator, dtype=torch.uint8)
    shape = (experts, n, (k + GROUP - 1) // GROUP)
    state = {
        "packed": _pack(codes.flatten(0, 1)).view(experts, n, -1),
        "zeros": torch.randint(6, 10, shape, generator=generator, dtype=torch.uint8),
        "scales": ((0.08 + 0.04 * torch.rand(shape, generator=generator)) / k**0.5).to(dtype),
        "input_scale": (0.75 + 0.5 * torch.rand(experts, k, generator=generator)).to(dtype),
    }
    return codes, state


def axis(layout, projection, key):
    # 每份投影堆叠为 [专家, N, K/压缩率]，input_scale 只有 [专家, K] 两维。
    if layout == "ep":
        return 0
    if layout != "tp":
        raise ValueError("仅支持 tp 或 ep")
    if projection == "down_proj":
        return -1
    return None if key == "input_scale" else 1


def partition(state, tp, layout, projection):
    if layout == "tp" and projection == "down_proj":
        if state["input_scale"].size(-1) % (GROUP * tp.size):
            raise ValueError("分片必须与完整量化组对齐")
    part = {}
    for key, tensor in state.items():
        dim = axis(layout, projection, key)
        part[key] = tensor if dim is None else tp.slice(tensor, dim)
    return part


def reconstruct(shards, layout, projection, key):
    dim = axis(layout, projection, key)
    if dim is not None:
        return torch.cat(shards, dim=dim)
    if not all(torch.equal(t, shards[0]) for t in shards[1:]):
        raise ValueError("复制到各 rank 的激活尺度不一致")
    return shards[0]


def fixture(cfg, dtype):
    rng = torch.Generator().manual_seed(SEED)
    e, h, f = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    bank = {}
    for name in PROJECTIONS:
        n, k = (h, f) if name == "down_proj" else (f, h)
        bank[name] = make_projection(e, n, k, rng, dtype)
    # 专门设计互异的路由分数。第一行只路由到后八名专家，其余各行交替跨分区。
    offsets = torch.tensor([0, 1, 4, 7, 8, 10, 12, 15])
    scores = ((torch.arange(e)[None] + offsets[:, None]) % e - 8).float() / 8
    x = torch.randn(len(offsets), h, generator=rng).to(dtype)
    x[:, :len(offsets)] = torch.eye(len(offsets))
    gate = torch.zeros(e, h, dtype=dtype)
    gate[:, :len(offsets)] = scores.T
    weights, indices = scores.softmax(-1).topk(cfg.num_experts_per_tok)
    weights /= weights.sum(-1, keepdim=True)
    return x, gate, bank, weights, indices


def reference(x, bank, weights, indices):
    """直接从原始码值计算 FP32 全量输出，绕过 Runtime 的解包、切片和稀疏分发。"""
    count = bank["gate_proj"][0].size(0)
    coeff = torch.zeros(len(x), count).scatter_(1, indices, weights)
    y = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(count):
        def project(name, inputs):
            raw, state = bank[name]
            cols = torch.arange(raw.size(-1)) // GROUP
            w = raw[expert].float() - state["zeros"][expert].float()[:, cols]
            w *= state["scales"][expert].float()[:, cols]
            return F.linear(inputs.float() / state["input_scale"][expert].float(), w)

        hidden = F.silu(project("gate_proj", x)) * project("up_proj", x)
        y += coeff[:, expert, None] * project("down_proj", hidden)
    return y


def collect(value, tp):
    parts = [torch.empty_like(value) for _ in range(tp.size)]
    dist.all_gather(parts, value.contiguous())
    return parts


def install(module, bank, tp, layout, device, native):
    """检查专家所有权与投影维度，再安装本地权重。此过程本身不涉及集合通信。"""
    ids = [int(key) for key in module.experts]
    count = bank["gate_proj"][0].size(0)
    owned = range(*tp.bounds(count)) if layout == "ep" else range(count)
    if ids != list(owned):
        raise ValueError("专家全局编号与预期分区不符")
    for name, (_, state) in bank.items():
        part = partition(state, tp, layout, name)
        for i, idx in enumerate(ids):
            tensors = {k: v[i].to(device) for k, v in part.items()}
            layer = W4Linear.from_packed(
                **tensors, in_features=tensors["input_scale"].numel(), group_size=GROUP,
                use_cuda_kernel=native,
            )
            expert = module.experts[str(idx)]
            expected = getattr(expert, name)
            if (expected.in_features, expected.out_features) != (layer.in_features, layer.out_features):
                raise ValueError(f"专家 {idx} 的 {name} 本地投影宽度错误")
            setattr(expert, name, layer)


def verify_buffers(module, bank, tp, layout):
    """从已安装的 buffer 跨卡重建，核对零点、尺度和原始码值。"""
    equal = True
    for name, (raw, state) in bank.items():
        modules = [getattr(expert, name) for expert in module.experts.values()]
        for key in FIELDS:
            local = torch.stack([getattr(layer, key) for layer in modules])
            full = reconstruct(collect(local, tp), layout, name, key).cpu()
            equal &= torch.equal(full, state[key])
            if key == "packed":
                equal &= torch.equal(unpack(full, raw.size(-1)), raw)
    return equal


@torch.no_grad()
def evaluate(tp, device, dtype, native):
    cfg = fixture_config()
    x, gate, bank, weights, indices = fixture(cfg, dtype)
    expected = reference(x, bank, weights, indices)
    x = x.to(device)
    atol, rtol = TOLERANCE[dtype]
    layouts = {}
    for layout in ("tp", "ep"):
        cfg.check(tp.size, layout)
        model = SparseMoE(cfg, tp=tp, expert_layout=layout).to(device=device, dtype=dtype)
        model.gate.weight.copy_(gate)
        install(model, bank, tp, layout, device, native)
        packed_ok = verify_buffers(model, bank, tp, layout)
        model.eval()
        prob, ids = model.route(x)
        route_ok = (torch.equal(ids.cpu(), indices) and prob.dtype == torch.float32
                    and torch.allclose(prob.cpu(), weights, rtol=1e-5, atol=1e-6))
        # 先检查混合路由，再检查 EP 的一侧没有命中专家时能否正常参与集合通信。
        output = model(x[None])[0]
        single = model(x[None, :1])[0]
        observed = torch.cat((output, single)).float()
        replicas = collect(observed, tp)
        target = torch.cat((expected, expected[:1]))
        same = torch.equal(replicas[0], replicas[1])
        finite = bool(torch.isfinite(observed).all())
        actual = observed.cpu()
        close = finite and torch.allclose(actual, target, rtol=rtol, atol=atol)
        flags = tp.gather((packed_ok, route_ok, close))
        packed_ok, route_ok, close = (all(group) for group in zip(*flags))
        down = next(iter(model.experts.values())).down_proj
        layouts[layout] = {
            "down_k": down.in_features, "groups": down.scales.size(-1),
            "local_experts": len(model.experts), "packed_equal": packed_ok,
            "routing_equal": route_ok, "ranks_equal": same, "output_close": close,
            "max_abs": (actual - target).abs().max().item() if finite else None,
            "passed": packed_ok and route_ok and same and close,
        }
    errors = [record["max_abs"] for record in layouts.values()]
    return {
        "fixture": "synthetic_qwen3_moe", "seed": SEED, "world_size": tp.size,
        "backend": dist.get_backend(), "devices": tp.gather(
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
        "torch": torch.__version__, "cuda": torch.version.cuda, "native": native,
        "dtype": str(dtype), "group_size": GROUP, "num_experts": cfg.num_experts,
        "top_k": cfg.num_experts_per_tok, "expert_width": cfg.moe_intermediate_size,
        "atol": atol, "rtol": rtol, "layouts": layouts,
        "max_abs": max(errors) if None not in errors else None,
        **{key: all(row[key] for row in layouts.values())
           for key in ("packed_equal", "routing_equal", "passed")},
    }


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name("." + path.name + ".pending")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32", "bfloat16"))
    parser.add_argument("--native", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/moe_check.json"))
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        parser.error("请通过 torchrun --standalone --nproc-per-node=2 -m scripts.check_moe 启动")
    dtype = getattr(torch, args.dtype or ("bfloat16" if args.device == "cuda" else "float32"))
    can_native = args.device == "cuda" and dtype != torch.float32
    native = can_native if args.native is None else args.native
    if native and not can_native:
        parser.error("原生解码要求 CUDA 与 float16 或 bfloat16")
    if int(os.environ["RANK"]) == 0:
        write(args.out, {"passed": False, "status": "incomplete"})
    with session(args.device) as (tp, device):
        result = evaluate(tp, device, dtype, native)
        if tp.rank == 0:
            write(args.out, result)
            print(f"MoE check: passed={result['passed']}, report={args.out}", flush=True)
        tp.barrier()
        if not result["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
