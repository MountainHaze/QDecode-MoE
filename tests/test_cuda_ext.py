"""需要 CUDA 的独立扩展测试，数值对照不经过量化模块的反量化函数。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from qdecode.cuda_ext import gemv
from scripts import sanitize
from scripts.sanitize import CASES, compare, make_case

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU 和 CUDA 工具链")


def test_reject_cpu_before_compilation():
    args, _ = make_case(0, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        gemv(*args)


def test_sanitizer_late_error_discards_report(tmp_path, monkeypatch):
    """仅模拟外层程序退出协议，验证迟到的错误不会留下成功结果。"""
    (tmp_path / "memcheck.json").write_text("stale", encoding="utf-8")
    (tmp_path / "run_status.json").write_text('{"racecheck": 0}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["sanitize", "--tool", "memcheck", "--out", str(tmp_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sanitize.shutil, "which", lambda _: "test-sanitizer")
    monkeypatch.setattr(sanitize, "load_extension", lambda: None)

    def fail_on_exit(cmd, **kwargs):
        Path(cmd[-1]).write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 86)

    monkeypatch.setattr(sanitize.subprocess, "run", fail_on_exit)
    with pytest.raises(SystemExit):
        sanitize.main()
    assert not (tmp_path / "memcheck.json").exists()
    assert not (tmp_path / ".memcheck.pending").exists()
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status == {"memcheck": 86}


@cuda
@pytest.mark.parametrize("index", range(len(CASES)))
def test_numeric(index):
    compare(index)


@cuda
def test_invalid_arguments():
    # 使用 7 组输入，少一组参数时须在 C++ 入口失败，不能触发非法全局访存。
    (x, packed, scales, zeros, group), _ = make_case(2)
    with pytest.raises(ValueError, match="group_size"):
        gemv(x, packed, scales, zeros, 0)
    with pytest.raises(RuntimeError, match="scales and zeros"):
        gemv(x, packed, scales[:, :-1].contiguous(), zeros, group)
    with pytest.raises(RuntimeError, match="packed must have shape"):
        gemv(x, packed[:, :-1].contiguous(), scales, zeros, group)
    with pytest.raises(RuntimeError, match="contiguous"):
        gemv(x, packed.T, scales, zeros, group)
    with pytest.raises(RuntimeError, match="int32"):
        gemv(x, packed.long(), scales, zeros, group)
    with pytest.raises(RuntimeError, match="same|share"):
        gemv(x, packed, scales, zeros.cpu(), group)


@cuda
def test_empty_batch_and_channels():
    (x, packed, scales, zeros, group), _ = make_case(2)
    assert gemv(x[:0], packed, scales, zeros, group).shape == (0, packed.size(0))
    assert gemv(x, packed[:0], scales[:0], zeros[:0], group).shape == (1, 0)


@cuda
def test_nondefault_stream_capture():
    # 捕获只记录当前流上的工作。若错误地使用默认流，重放后不会随输入变化更新。
    args, expected = make_case(2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gemv(*args)  # 在捕获前完成编译及模块加载。
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = gemv(*args)
    graph.replay()
    torch.testing.assert_close(output.cpu(), expected, atol=1e-3, rtol=2e-3)
    args[0].zero_()
    graph.replay()
    assert output.count_nonzero().item() == 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="跨卡保护需要两张 GPU")
def test_device_guard_restores_previous_device():
    with torch.cuda.device(0):
        args, expected = make_case(2, "cuda:1")
        result = gemv(*args)
        assert result.device.index == 1
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(result.cpu(), expected, atol=1e-3, rtol=2e-3)
