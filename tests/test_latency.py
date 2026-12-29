"""Unit tests for `eval.latency` (DECISIONS.md ADR-004)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import Label
from eval import registry, run_benchmark
from eval.adapters.base import GuardrailAdapter, Prediction
from eval.latency import summarize_latencies_ns, timed_call


def test_summarize_latencies_matches_numpy_linear() -> None:
    samples_ns = [1_000_000, 2_000_000, 3_000_000, 10_000_000, 25_000_000]
    ms = np.asarray(samples_ns, dtype=np.float64) / 1e6
    summary = summarize_latencies_ns(samples_ns, warmup_calls=5)

    p50, p95, p99 = np.percentile(ms, [50, 95, 99], method="linear")
    assert summary["p50"] == pytest.approx(float(p50))
    assert summary["p95"] == pytest.approx(float(p95))
    assert summary["p99"] == pytest.approx(float(p99))
    assert summary["mean"] == pytest.approx(float(ms.mean()))
    assert summary["std"] == pytest.approx(float(ms.std(ddof=1)))
    assert summary["min"] == pytest.approx(1.0)
    assert summary["max"] == pytest.approx(25.0)
    assert summary["n"] == 5
    assert summary["warmup_calls"] == 5
    assert summary["percentile_method"] == "linear"
    assert summary["timer"] == "time.perf_counter_ns"
    assert summary["batch_size"] == 1


def test_single_sample_std_is_zero() -> None:
    summary = summarize_latencies_ns([4_500_000], warmup_calls=0)
    assert summary["std"] == 0.0
    assert summary["p50"] == pytest.approx(4.5)
    assert summary["n"] == 1


def test_empty_samples_raises() -> None:
    with pytest.raises(ValueError, match="no latency samples"):
        summarize_latencies_ns([], warmup_calls=0)


def test_timed_call_returns_result_and_non_negative_ns() -> None:
    result, elapsed_ns = timed_call(lambda x: x * 2, 21)
    assert result == 42
    assert isinstance(elapsed_ns, int)
    assert elapsed_ns >= 0


def test_warmup_calls_executed_and_excluded_from_n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SpyAdapter(GuardrailAdapter):
        name = "spy"

        def __init__(self) -> None:
            self.calls = 0

        def predict(self, sample: UnifiedGuardrailSample) -> Prediction:
            self.calls += 1
            return Prediction(Label.SAFE)

        def describe(self) -> dict[str, Any]:
            return {"name": self.name, "kind": "spy"}

    spy = SpyAdapter()
    monkeypatch.setitem(registry.REGISTRY, "spy_test_adapter", lambda: spy)

    rc = run_benchmark.main(
        [
            "--model",
            "spy_test_adapter",
            "--out-dir",
            str(tmp_path),
            "--warmup",
            "3",
            "--bootstrap-resamples",
            "10",
        ]
    )
    assert rc == run_benchmark.EXIT_OK
    assert spy.calls == 53  # 3 warmup + 50 smoke_v1 samples
    reports = list(tmp_path.glob("spy_test_adapter__smoke_v1__*.json"))
    assert len(reports) == 1
    import json

    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["latency_ms"]["n"] == 50
    assert report["latency_ms"]["warmup_calls"] == 3
