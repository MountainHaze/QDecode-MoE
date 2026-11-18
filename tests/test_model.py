"""CPU 上验证小型 Qwen2 解码器。仅使用随机权重，不访问模型仓库。"""

import os
from dataclasses import asdict, replace

import pytest
import torch

from qdecode.config import ModelConfig
from qdecode.model import Decoder, KVCache


@pytest.fixture
def config():
    return ModelConfig(
        vocab_size=53,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )


@pytest.fixture
def tokens(config):
    rng = torch.Generator(device="cpu").manual_seed(1024)
    return torch.randint(0, config.vocab_size, (2, 9), generator=rng, device="cpu")


def _new_decoder(config, **kwargs):
    # 只设置当前 CPU 随机状态，不影响其他测试的权重初始化。
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(923)
        return Decoder(config, **kwargs).eval()


@pytest.mark.parametrize("lengths", [(1,) * 9, (3, 2, 3, 1)])
@pytest.mark.parametrize(
    "backend,softcap", [("sdpa", None), ("torch", None), ("auto", 0.5)]
)
@torch.inference_mode()
def test_cache_matches_complete_forward(config, tokens, lengths, backend, softcap):
    model = _new_decoder(config, backend=backend, softcap=softcap)
    expected = model(tokens, last_only=False)
    cache = KVCache(capacity=tokens.size(1))
    segments = []
    buffers = {}
    for piece in tokens.split(lengths, dim=1):
        start = cache.position
        segments.append(model(piece, cache, last_only=False))
        # 每个请求推进一次，各层共享同一个起点。
        assert cache.position == start + piece.size(1)
        assert len(cache.data) == config.num_hidden_layers
        for index, (k, v) in cache.data.items():
            assert k.shape == v.shape == (
                tokens.size(0), config.num_key_value_heads, cache.capacity, config.head_dim
            )
            if start == 0:
                buffers[index] = (k, v)
            else:
                assert k is buffers[index][0] and v is buffers[index][1]

    assert cache.position == tokens.size(1)
    torch.testing.assert_close(
        torch.cat(segments, dim=1), expected, rtol=2e-5, atol=2e-5
    )
    torch.testing.assert_close(model(tokens), expected[:, -1:], rtol=2e-5, atol=2e-5)


@torch.inference_mode()
def test_cache_overflow_preserves_prefix(config, tokens):
    model = _new_decoder(config)
    cache = KVCache(capacity=5)
    model(tokens[:, :4], cache)
    prefix = {
        i: (k[:, :, :4].clone(), v[:, :, :4].clone())
        for i, (k, v) in cache.data.items()
    }
    with pytest.raises(ValueError):
        model(tokens[:, 4:6], cache)
    assert cache.position == 4
    for i, (k, v) in cache.data.items():
        assert torch.equal(k[:, :, :4], prefix[i][0])
        assert torch.equal(v[:, :, :4], prefix[i][1])
    # 错误恢复后仍能复用最后一个空位。
    out = model(tokens[:, 4:5], cache)
    torch.testing.assert_close(out, model(tokens[:, :5]), rtol=2e-5, atol=2e-5)
    assert cache.position == cache.capacity


@torch.inference_mode()
def test_cache_rejects_incompatible_requests(config, tokens):
    model = _new_decoder(config)
    cache = KVCache(capacity=9)
    model(tokens[:, :3], cache)
    with pytest.raises(ValueError):
        model(tokens[:1, 3:4], cache)
    block = torch.zeros(2, 2, 1, config.head_dim, dtype=torch.float64)
    with pytest.raises(ValueError):
        cache.append(0, block, block)
    # 第二层前缀损坏时，即使第一层已写入新 token，请求游标也不能前移。
    cache.data.pop(1)
    with pytest.raises(RuntimeError):
        model(tokens[:, 3:4], cache)
    assert cache.position == 3


@torch.inference_mode()
def test_context_limit_and_tied_weights(config, tokens):
    config = replace(config, tie_word_embeddings=True, max_position_embeddings=4)
    model = _new_decoder(config)
    assert model.lm_head.weight is model.embed_tokens.weight
    cache = KVCache(capacity=8)
    for malformed in (tokens[:, :0], tokens[0], tokens[:, :5]):
        with pytest.raises(ValueError):
            model(malformed, cache)
    assert cache.position == 0 and not cache.data
    model(tokens[:, :4], cache)
    with pytest.raises(ValueError):
        model(tokens[:, 4:5], cache)
    assert cache.position == 4


@pytest.mark.skipif(
    os.getenv("QDECODE_TEST_HF") != "1",
    reason="设置 QDECODE_TEST_HF=1 启用 transformers 本地随机权重对照",
)
@torch.inference_mode()
def test_logits_match_random_huggingface_qwen2(config, tokens):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    fields = asdict(config)
    fields.pop("model_type")
    # 新版本将 RoPE 配置置于嵌套字典，旧版本保留顶层 rope_theta。
    if "rope_parameters" in Qwen2Config().to_dict():
        fields["rope_parameters"] = {
            "rope_type": "default", "rope_theta": fields.pop("rope_theta")
        }
    hf_config = Qwen2Config(**fields)
    hf_config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(719)
        reference = Qwen2ForCausalLM(hf_config).float().eval()
    model = _new_decoder(config, backend="sdpa")
    state = {
        name.removeprefix("model."): value
        for name, value in reference.state_dict().items()
    }
    model.load_state_dict(state, strict=True)
    expected = reference(input_ids=tokens, use_cache=False).logits
    actual = model(tokens, last_only=False)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    cache = KVCache(capacity=tokens.size(1))
    model(tokens[:, :6], cache)
    tail = model(tokens[:, 6:], cache, last_only=False)
    torch.testing.assert_close(tail, expected[:, 6:], atol=1e-5, rtol=1e-4)
