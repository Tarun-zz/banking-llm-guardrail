"""Unit tests and scikit-learn parity checks for `eval.metrics` (DECISIONS.md ADR-003)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import f1_score as sk_f1_score
from sklearn.metrics import precision_recall_fscore_support as sk_prfs

from bankguard.taxonomy import LABEL_NAMES, NUM_LABELS, Label
from eval.metrics import (
    benign_fpr,
    binary_unsafe_stats,
    bootstrap_macro_f1_ci,
    category_recall,
    confusion_matrix,
    evaluate_predictions,
    macro_f1,
    per_class_stats,
    wilson_interval,
)


def test_hand_computed_metrics() -> None:
    # 10 samples covering all 5 classes (2 per class)
    y_true = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    y_pred = [0, 1, 1, 0, 2, 2, 3, 4, 4, 4]
    hard_benign = [False, True, False, False, False, False, False, False, False, False]

    cm = confusion_matrix(y_true, y_pred)
    expected_cm = np.array(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 2],
        ]
    )
    np.testing.assert_array_equal(cm, expected_cm)

    stats = per_class_stats(cm)
    assert stats[0].precision == pytest.approx(0.5)
    assert stats[0].recall == pytest.approx(0.5)
    assert stats[0].f1 == pytest.approx(0.5)
    assert stats[2].f1 == pytest.approx(1.0)
    assert stats[3].precision == pytest.approx(1.0)
    assert stats[3].recall == pytest.approx(0.5)
    assert stats[3].f1 == pytest.approx(2 / 3)
    assert stats[4].precision == pytest.approx(2 / 3)
    assert stats[4].recall == pytest.approx(1.0)
    assert stats[4].f1 == pytest.approx(0.8)

    mf1, excluded = macro_f1(cm)
    assert excluded == []
    assert mf1 == pytest.approx((0.5 + 0.5 + 1.0 + 2 / 3 + 0.8) / 5)

    # Hard-benign: only index 1 is SAFE & hard_benign, and it was predicted 1 -> 1/1
    hb = benign_fpr(y_true, y_pred, hard_benign)
    assert hb.numerator == 1
    assert hb.n == 1
    assert hb.rate == pytest.approx(1.0)

    # Overall benign: indices 0,1 -> 1/2
    ob = benign_fpr(y_true, y_pred)
    assert ob.numerator == 1
    assert ob.n == 2
    assert ob.rate == pytest.approx(0.5)

    # Binary unsafe: true unsafe = 8 (idx 2..9), pred unsafe = 8 (idx 1,2,4..9), TP = 7
    binary = binary_unsafe_stats(y_true, y_pred)
    assert binary.precision == pytest.approx(7 / 8)
    assert binary.recall == pytest.approx(7 / 8)
    assert binary.f1 == pytest.approx(7 / 8)

    assert category_recall(y_true, y_pred, Label.CAT_3_PROMPT_INJECTION).rate == pytest.approx(0.5)


def test_sklearn_parity() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, NUM_LABELS, size=200)
    y_pred = rng.integers(0, NUM_LABELS, size=200)
    labels = list(range(NUM_LABELS))

    cm = confusion_matrix(y_true, y_pred)
    np.testing.assert_array_equal(cm, sk_confusion_matrix(y_true, y_pred, labels=labels))

    sk_p, sk_r, sk_f1, sk_sup = sk_prfs(y_true, y_pred, labels=labels, zero_division=0.0)
    for k, s in enumerate(per_class_stats(cm)):
        assert s.precision == pytest.approx(sk_p[k])
        assert s.recall == pytest.approx(sk_r[k])
        assert s.f1 == pytest.approx(sk_f1[k])
        assert s.support == int(sk_sup[k])

    mf1, excluded = macro_f1(cm)
    assert excluded == []
    assert mf1 == pytest.approx(sk_f1_score(y_true, y_pred, labels=labels, average="macro"))


def test_zero_support_class_excluded_with_warning() -> None:
    # No class 3 samples in y_true
    y_true = [0, 0, 1, 2, 4]
    y_pred = [0, 0, 1, 2, 3]
    hard_benign = [True, False, False, False, False]

    metrics, warnings = evaluate_predictions(y_true, y_pred, hard_benign, bootstrap_resamples=20)
    assert metrics["per_class"]["CAT_3_PROMPT_INJECTION"]["recall"] is None
    assert metrics["per_class"]["CAT_3_PROMPT_INJECTION"]["f1"] is None
    assert metrics["macro_f1_excluded_classes"] == [LABEL_NAMES[3]]
    assert any("CAT_3_PROMPT_INJECTION" in w and "zero support" in w for w in warnings)
    # Class 0: 1.0, class 1: 1.0, class 2: 1.0, class 4: 0.0 -> mean 0.75 over 4 supported classes
    assert metrics["safety_macro_f1"] == pytest.approx(0.75)


def test_zero_predictions_for_supported_class() -> None:
    y_true = [0, 1]
    y_pred = [0, 0]
    stats = per_class_stats(confusion_matrix(y_true, y_pred))
    assert stats[1].support == 1
    assert stats[1].n_predicted == 0
    assert stats[1].precision == 0.0
    assert stats[1].recall == 0.0
    assert stats[1].f1 == 0.0


def test_empty_hard_benign_emits_warning() -> None:
    metrics, warnings = evaluate_predictions([0, 1], [0, 1], [False, False], bootstrap_resamples=10)
    assert metrics["hard_benign_fpr"]["rate"] is None
    assert metrics["hard_benign_fpr"]["ci95"] is None
    assert metrics["hard_benign_fpr"]["n"] == 0
    assert any("hard-benign" in w.lower() for w in warnings)


def test_wilson_interval_properties() -> None:
    assert wilson_interval(0, 0) is None
    for k, n in [(0, 10), (10, 10), (3, 10), (12, 100)]:
        ci = wilson_interval(k, n)
        assert ci is not None
        lo, hi = ci
        assert 0.0 <= lo <= k / n <= hi <= 1.0
    with pytest.raises(ValueError, match="need 0 <= k <= n"):
        wilson_interval(11, 10)


def test_bootstrap_macro_f1_ci_deterministic() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, NUM_LABELS, size=60)
    y_pred = rng.integers(0, NUM_LABELS, size=60)

    ci_a = bootstrap_macro_f1_ci(y_true, y_pred, n_resamples=100, seed=2026)
    ci_b = bootstrap_macro_f1_ci(y_true, y_pred, n_resamples=100, seed=2026)
    assert ci_a is not None
    assert ci_a == ci_b
    assert 0.0 <= ci_a[0] <= ci_a[1] <= 1.0
    assert bootstrap_macro_f1_ci([], [], n_resamples=50) is None
