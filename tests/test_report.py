"""合成的小整数只用于检验统计逻辑，不作为性能记录发布。"""

from copy import deepcopy

import pytest

from scripts.report import checks, compare, metrics


def record():
    return {
        "schema": 1, "torch": "test", "cuda": None, "mode": "float",
        "tp": 2, "config": {}, "hardware": [{"name": "fake"}] * 2,
        "timestamp_utc": "unit-test", "origin_name": "unit-test", "origin_bytes": 1024,
        "weights_bytes": 1024, "backend": "torch", "native": False, "softcap": None,
        "prefill_chunk": 8, "prompt_tokens": 4, "prompt_sha256": "fixture",
        "output_tokens": 8, "repeats": 1, "warmup": 1,
        "trials": [{"ranks": [
            {"rank": 0, "seconds": 2, "peak_allocated": 1 << 30, "output_hash": "a"},
            {"rank": 1, "seconds": 4, "peak_allocated": 2 << 30, "output_hash": "a"},
        ]}],
    }


def test_recompute_instead_of_trusting_summary():
    base = record()
    base["median_tok_s"] = 999
    assert metrics(base) == ([2.0], [1.0, 2.0])
    trial = deepcopy(base)
    trial.update(mode="w4a16", weights_bytes=512)
    assert "-50.00%" in "\n".join(compare(base, trial))
    trial["prompt_sha256"] = "unrelated"
    with pytest.raises(ValueError, match="prompt_sha256"):
        compare(base, trial)


def test_bad_ranks_and_missing_results(tmp_path):
    rec = record()
    rec["trials"][0]["ranks"][0]["output_hash"] = "different"
    with pytest.raises(ValueError, match="不一致"):
        metrics(rec)
    assert "暂无完整记录" in "\n".join(checks(tmp_path))
