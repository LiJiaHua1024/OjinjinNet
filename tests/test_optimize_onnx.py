"""Bitwise-exactness and integrity tests for tools/optimize_onnx.py."""

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import optimize_onnx  # noqa: E402

ort = pytest.importorskip("onnxruntime")

CASES = [(1, 32, 32), (3, 64, 50), (8, 64, 64), (2, 17, 11)]


def _feeds(batch, length, valid):
    rng = np.random.default_rng(batch * 1000 + length)
    ids = rng.integers(0, 1000, (batch, length), dtype=np.int64)
    mask = np.ones((batch, length), dtype=np.int64)
    if valid < length:
        mask[:, valid:] = 0
    return {"input_ids": ids, "attention_mask": mask}


@pytest.fixture(params=["lite", "pro", "nano"])
def optimized(request, tmp_path):
    src = ROOT / "models" / request.param / "model_int8.onnx"
    if not src.exists():
        pytest.skip(f"{request.param} model not present")
    dst = tmp_path / "opt.onnx"
    applied = optimize_onnx.optimize(str(src), str(dst))
    return request.param, src, dst, applied


def test_patterns_applied(optimized):
    variant, _, _, applied = optimized
    if variant == "nano":
        assert "channel-split" in applied
        assert "constants-to-initializers" in applied
    else:
        assert "attention-mask" in applied
        assert "token-type-fold" in applied
        assert "reshape-shape-direct" in applied


def test_output_bitwise_identical(optimized):
    _, src, dst, _ = optimized
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    reference = ort.InferenceSession(
        str(src), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    optimized_sess = ort.InferenceSession(
        str(dst), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    for batch, length, valid in CASES:
        feeds = _feeds(batch, length, valid)
        expected = reference.run(None, feeds)
        actual = optimized_sess.run(None, feeds)
        assert len(expected) == len(actual)
        for exp, act in zip(expected, actual):
            assert np.array_equal(exp, act), (
                f"outputs differ at batch={batch} length={length}"
            )


def test_node_count_reduced_and_valid(optimized):
    _, src, dst, applied = optimized
    before = len(onnx.load(str(src)).graph.node)
    after = len(onnx.load(str(dst)).graph.node)
    assert after < before
    onnx.checker.check_model(str(dst))


def test_nano_cascade_bitwise(tmp_path):
    src = ROOT / "models" / "nano" / "model_cascade_int8.onnx"
    if not src.exists():
        pytest.skip("cascade model not present")
    dst = tmp_path / "opt.onnx"
    applied = optimize_onnx.optimize(str(src), str(dst))
    assert "channel-split" in applied
    assert "constants-to-initializers" in applied
    reference = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    optimized_sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    feeds = _feeds(3, 50, 20)
    for exp, act in zip(reference.run(None, feeds), optimized_sess.run(None, feeds)):
        assert np.array_equal(exp, act)
