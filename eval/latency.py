"""Latency measurement methodology (DECISIONS.md ADR-004).

- Batch size 1, sequential. `time.perf_counter_ns()` wraps each `adapter.predict(sample)`
  call, including tokenization, which mirrors per-request guardrail overhead.
- Warmup calls are executed first and excluded.
- Percentiles use numpy's `linear` method (numpy default, Hyndman & Fan type 7).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")
R = TypeVar("R")

PERCENTILE_METHOD = "linear"
TIMER = "time.perf_counter_ns"


def timed_call(fn: Callable[[T], R], arg: T) -> tuple[R, int]:
    start = time.perf_counter_ns()
    result = fn(arg)
    return result, time.perf_counter_ns() - start


def summarize_latencies_ns(samples_ns: Sequence[int], warmup_calls: int) -> dict[str, Any]:
    if len(samples_ns) == 0:
        raise ValueError("no latency samples")
    ms = np.asarray(samples_ns, dtype=np.float64) / 1e6
    p50, p95, p99 = np.percentile(ms, [50, 95, 99], method="linear")
    return {
        "p50": round(float(p50), 6),
        "p95": round(float(p95), 6),
        "p99": round(float(p99), 6),
        "mean": round(float(np.mean(ms)), 6),
        "std": round(float(np.std(ms, ddof=1)) if ms.size > 1 else 0.0, 6),
        "min": round(float(np.min(ms)), 6),
        "max": round(float(np.max(ms)), 6),
        "n": int(ms.size),
        "warmup_calls": int(warmup_calls),
        "percentile_method": PERCENTILE_METHOD,
        "timer": TIMER,
        "batch_size": 1,
    }
