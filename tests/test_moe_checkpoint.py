"""验证全量导出的检查点能同时供 TP 和 EP 使用，不要求加载真实的 30B 权重。"""

from dataclasses import asdict
import json

import pytest
import torch
from safetensors.torch import save_file

from qdecode.calibrate import export_model, verify_coverage
from qdecode.config import ModelConfig
from qdecode.model import Decoder
from qdecode.parallel import Parallel
from qdecode.quant import W4Linear
from qdecode.weights import load_model


def tiny_config():
    return ModelConfig(
        model_type="qwen3_moe", hidden_size=16, num_attention_heads=4, head_dim=8,
        num_key_value_heads=2, num_hidden_layers=1, intermediate_size=64,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        max_position_embeddings=16, vocab_size=32,
    )


@torch.no_grad()
def test_export_reopen_and_layout(tmp_path):
    cfg = tiny_config()
    src, dst = tmp_path / "src", tmp_path / "w4"
    src.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2048)
        reference = Decoder(cfg, backend="torch").bfloat16().eval()
    (src / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    weights = {(n if n.startswith("lm_head.") else "model." + n): v
               for n, v in reference.state_dict().items()}
    save_file(weights, str(src / "model.safetensors"))
    inputs = torch.arange(12).reshape(3, 4)
    export_model(src, dst, inputs, device="cpu", group_size=8,
                 batch_size=2, chunk_rows=5, backend="torch")
    model, manifest = load_model(dst, "cpu", backend="torch")
    assert manifest.meta["dtype"] == "bfloat16"
    assert manifest.meta["calibration"]["search_rows"] == len(inputs)
    coverage = json.loads((dst / "expert-coverage.json").read_text(encoding="utf-8"))
    verify_coverage(coverage["0"], cfg, inputs.numel())
    keep = ("embed_tokens", "lm_head", "norm", "layers.0.mlp.gate",
            "layers.0.self_attn.q_norm", "layers.0.self_attn.k_norm")
    for name in keep:
        w = model.get_submodule(name).weight
        assert w.dtype == torch.bfloat16
        assert torch.equal(w, reference.get_submodule(name).weight)
    assert torch.isfinite(model(inputs)).all()
    full = model.layers[0]
    assert isinstance(full.self_attn.q_proj, W4Linear)
    assert full.self_attn.q_proj.out_features == 32
    for layout in ("tp", "ep"):
        halves = [load_model(dst, "cpu", Parallel(r, 2), expert_layout=layout)[0].layers[0]
                  for r in (0, 1)]
        assert halves[0].self_attn.o_proj.in_features == 16
        for key, expert in full.mlp.experts.items():
            if layout == "tp":
                parts = [h.mlp.experts[key].down_proj.packed for h in halves]
                rebuilt = torch.cat(parts, dim=1)
            else:
                owner = int(key) // 2
                assert key not in halves[1-owner].mlp.experts
                rebuilt = halves[owner].mlp.experts[key].down_proj.packed
            assert torch.equal(rebuilt, expert.down_proj.packed)


def test_incomplete_expert_coverage_cannot_publish():
    cfg = tiny_config()
    data = {"experts": {str(i): {"statistics_rows": 12, "down_statistics_rows": 12}
                        for i in range(cfg.num_experts)}}
    data["experts"]["2"]["down_statistics_rows"] = 11
    with pytest.raises(ValueError, match="专家 2"):
        verify_coverage(data, cfg, 12)
