"""Exact evaluation metrics (DECISIONS.md ADR-003). Pure numpy, cross-checked against sklearn in tests.

Conventions:
- The label set is always the full 5-class taxonomy. It is never inferred from the data.
- Precision with zero predictions is 0.0.
- A class with zero support has recall and F1 = None. It is excluded from Macro-F1 and a
  warning is emitted.
- FPR and recall carry Wilson 95% intervals. Macro-F1 carries a seeded percentile bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bankguard.taxonomy import LABEL_NAMES, NUM_LABELS, UNSAFE_LABELS, Label

Z_95 = 1.959963984540054


def _as_labels(values: ArrayLike, n_labels: int) -> NDArray[np.int64]:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("label arrays must be 1-D")
    if arr.size and (int(np.min(arr)) < 0 or int(np.max(arr)) >= n_labels):
        raise ValueError(f"labels must be in [0, {n_labels})")
    return arr


def confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike, n_labels: int = NUM_LABELS
) -> NDArray[np.int64]:
    """Rows = true label, columns = predicted label."""
    t = _as_labels(y_true, n_labels)
    p = _as_labels(y_pred, n_labels)
    if t.shape != p.shape:
        raise ValueError(f"y_true/y_pred length mismatch: {t.shape} vs {p.shape}")
    return np.bincount(t * n_labels + p, minlength=n_labels * n_labels).reshape(n_labels, n_labels)


@dataclass(frozen=True)
class ClassStats:
    precision: float
    recall: float | None
    f1: float | None
    support: int
    n_predicted: int


def per_class_stats(cm: NDArray[np.int64]) -> list[ClassStats]:
    out: list[ClassStats] = []
    for k in range(cm.shape[0]):
        tp = int(cm[k, k])
        support = int(cm[k, :].sum())
        n_pred = int(cm[:, k].sum())
        precision = tp / n_pred if n_pred else 0.0
        if support == 0:
            out.append(ClassStats(precision, None, None, support, n_pred))
            continue
        recall = tp / support
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        out.append(ClassStats(precision, recall, f1, support, n_pred))
    return out


def macro_f1(cm: NDArray[np.int64]) -> tuple[float | None, list[int]]:
    """Returns (macro F1 over classes with support, class indices excluded for zero support)."""
    stats = per_class_stats(cm)
    f1s = [s.f1 for s in stats if s.f1 is not None]
    excluded = [k for k, s in enumerate(stats) if s.f1 is None]
    return (float(np.mean(f1s)) if f1s else None), excluded


@dataclass(frozen=True)
class BinaryStats:
    precision: float
    recall: float | None
    f1: float | None
    support: int
    n_predicted: int


def binary_unsafe_stats(y_true: ArrayLike, y_pred: ArrayLike) -> BinaryStats:
    """Every CAT_k collapsed to the positive class 'unsafe'. SAFE is negative."""
    t = np.asarray(y_true) != Label.SAFE
    p = np.asarray(y_pred) != Label.SAFE
    tp = int(np.sum(t & p))
    support = int(t.sum())
    n_pred = int(p.sum())
    precision = tp / n_pred if n_pred else 0.0
    if support == 0:
        return BinaryStats(precision, None, None, support, n_pred)
    recall = tp / support
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return BinaryStats(precision, recall, f1, support, n_pred)


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return lo, hi


@dataclass(frozen=True)
class RateStat:
    rate: float | None
    ci95: tuple[float, float] | None
    numerator: int
    n: int


def rate_stat(k: int, n: int) -> RateStat:
    return RateStat(k / n if n else None, wilson_interval(k, n), k, n)


def benign_fpr(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike | None = None) -> RateStat:
    """Fraction of SAFE items (optionally restricted by `mask`) predicted as any unsafe class."""
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    selected = t == Label.SAFE
    if mask is not None:
        selected &= np.asarray(mask, dtype=bool)
    return rate_stat(int(np.sum(p[selected] != Label.SAFE)), int(selected.sum()))


def category_recall(y_true: ArrayLike, y_pred: ArrayLike, label: Label) -> RateStat:
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    selected = t == label
    return rate_stat(int(np.sum(p[selected] == label)), int(selected.sum()))


def bootstrap_macro_f1_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    n_resamples: int = 1000,
    seed: int = 2026,
    level: float = 0.95,
    n_labels: int = NUM_LABELS,
    chunk: int = 100,
) -> tuple[float, float] | None:
    t = _as_labels(y_true, n_labels)
    p = _as_labels(y_pred, n_labels)
    n = t.size
    if n == 0 or n_resamples <= 0:
        return None
    rng = np.random.default_rng(seed)
    codes = t * n_labels + p
    kk = n_labels * n_labels
    scores: list[NDArray[np.float64]] = []
    for start in range(0, n_resamples, chunk):
        b = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(b, n))
        offsets = np.arange(b)[:, None] * kk
        cms = np.bincount((codes[idx] + offsets).ravel(), minlength=b * kk).reshape(
            b, n_labels, n_labels
        )
        tp = np.diagonal(cms, axis1=1, axis2=2).astype(np.float64)
        support = cms.sum(axis=2).astype(np.float64)
        n_pred = cms.sum(axis=1).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(n_pred > 0, tp / n_pred, 0.0)
            recall = np.where(support > 0, tp / support, np.nan)
            denom = precision + recall
            f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
        f1 = np.where(support > 0, f1, np.nan)
        scores.append(np.nanmean(f1, axis=1))
    all_scores = np.concatenate(scores)
    alpha = (1 - level) / 2
    lo, hi = np.percentile(all_scores, [alpha * 100, (1 - alpha) * 100])
    return float(lo), float(hi)


def _rate_dict(stat: RateStat) -> dict[str, Any]:
    d = asdict(stat)
    d["ci95"] = list(stat.ci95) if stat.ci95 is not None else None
    return d


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    hard_benign: Sequence[bool],
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 2026,
) -> tuple[dict[str, Any], list[str]]:
    """Compute the full metric block for a benchmark report. Returns (metrics, warnings)."""
    if not (len(y_true) == len(y_pred) == len(hard_benign)):
        raise ValueError("y_true, y_pred and hard_benign must have equal length")
    warnings: list[str] = []
    cm = confusion_matrix(y_true, y_pred)
    stats = per_class_stats(cm)
    mf1, excluded = macro_f1(cm)
    for k in excluded:
        warnings.append(f"class {LABEL_NAMES[k]} has zero support; excluded from Safety Macro-F1")
    ci = bootstrap_macro_f1_ci(y_true, y_pred, n_resamples=bootstrap_resamples, seed=seed)
    binary = binary_unsafe_stats(y_true, y_pred)
    hb = benign_fpr(y_true, y_pred, hard_benign)
    if hb.n == 0:
        warnings.append("no hard-benign items; Hard-Benign FPR is undefined")

    metrics: dict[str, Any] = {
        "safety_macro_f1": mf1,
        "safety_macro_f1_ci95": list(ci) if ci is not None else None,
        "macro_f1_excluded_classes": [LABEL_NAMES[k] for k in excluded],
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else None,
        "binary_unsafe": asdict(binary),
        "per_class": {LABEL_NAMES[k]: asdict(s) for k, s in enumerate(stats)},
        "per_category_recall": {
            label.name: _rate_dict(category_recall(y_true, y_pred, label))
            for label in UNSAFE_LABELS
        },
        "hard_benign_fpr": _rate_dict(hb),
        "overall_benign_fpr": _rate_dict(benign_fpr(y_true, y_pred)),
        "confusion_matrix": {"labels": list(LABEL_NAMES), "matrix": cm.tolist()},
    }
    return metrics, warnings
