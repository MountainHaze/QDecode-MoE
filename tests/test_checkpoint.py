"""从小型浮点分片导出真实格式，再校验各精度和张量并行切片。无需外部权重。"""

import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from qdecode.calibrate import calibration_tokens, export_model
from qdecode.config import ModelConfig
from qdecode.generation import generate
from qdecode.model import Decoder
from qdecode.parallel import COLUMN, ROW, Parallel
from qdecode.weights import Weights, load_model


@pytest.fixture
def fixture(tmp_path):
    cfg = ModelConfig(vocab_size=48, hidden_size=32, num_hidden_layers=1,
                      intermediate_size=64, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(901)
        model = Decoder(cfg).eval()
    src = tmp_path / "float"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    state = {(k if k.startswith("lm_head.") else "model." + k): t for k, t in model.state_dict().items()}
    index = {}
    for rank in (0, 1):
        name = f"model-{rank}.safetensors"
        part = dict(list(state.items())[rank::2])
        save_file(part, str(src / name))
        index.update(dict.fromkeys(part, name))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    return src, model, torch.arange(16).reshape(2, 8)


@torch.no_grad()
def test_unchanged_fp_model(fixture):
    src, original, ids = fixture
    loaded, weights = load_model(src, "cpu")
    assert weights.mode == "float"
    torch.testing.assert_close(loaded(ids), original(ids), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(generate(loaded, ids[:1], 4, prefill_chunk=3),
                               generate(original, ids[:1], 4))


@pytest.mark.parametrize("mode", ["w4a16", "w8a8", "fp8"])
@torch.no_grad()
def test_quantized_roundtrip_and_tp_slicing(fixture, tmp_path, mode):
    src, _, ids = fixture
    out = tmp_path / mode
    export_model(src, out, ids, device="cpu", mode=mode, group_size=8, rows=8)
    with pytest.raises(FileExistsError):
        export_model(src, out, ids, device="cpu")
    full, weights = load_model(out, "cpu")
    assert weights.meta["calibration"]["shape"] == [2, 8]
    assert torch.isfinite(full(ids, last_only=False)).all()
    shards = [load_model(out, "cpu", Parallel(i, 2))[0] for i in range(2)]
    for path in COLUMN + ROW:
        target = full.layers[0].get_submodule(path)
        partial = [m.layers[0].get_submodule(path) for m in shards]
        axis = 0 if path in COLUMN else 1
        dense = torch.cat([m.dequantize() for m in partial], dim=axis)
        torch.testing.assert_close(dense, target.dequantize())
        if axis == 1:
            torch.testing.assert_close(torch.cat([m.input_scale for m in partial]), target.input_scale)
        else:
            for m in partial:
                torch.testing.assert_close(m.input_scale, target.input_scale)


def test_no_split_inside_packed_group(fixture, tmp_path):
    src, _, ids = fixture
    out = tmp_path / "unaligned"
    export_model(src, out, ids, device="cpu", group_size=12)
    with pytest.raises(ValueError, match="边界对齐"):
        Weights(out).linear(0, "self_attn.o_proj", Parallel(1, 2), "cpu", torch.float32, False)


def test_short_corpus_is_not_repeated(tmp_path):
    class Tokenizer:
        def encode(self, text, **options):
            return list(range(len(text)))

    path = tmp_path / "samples.txt"
    path.write_text("编写代码", encoding="utf-8")
    assert calibration_tokens(Tokenizer(), path, 2, 2).tolist() == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="实际仅有"):
        calibration_tokens(Tokenizer(), path, 3, 2)
