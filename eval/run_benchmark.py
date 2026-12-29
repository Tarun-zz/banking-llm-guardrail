"""Frozen evaluation harness entrypoint.

    python -m eval.run_benchmark --model dummy_always_safe
    python -m eval.run_benchmark --model llama_guard_3_1b --dataset data/frozen/test_bankguard.jsonl

Exit codes: 0 ok | 2 dataset not frozen | 3 report failed schema validation | 4 unknown model
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import jsonschema

from eval.adapters.base import Prediction
from eval.dataset import FrozenDatasetError, load_frozen_dataset
from eval.latency import summarize_latencies_ns, timed_call
from eval.metrics import evaluate_predictions
from eval.registry import available_models, create_adapter
from eval.report import (
    HARNESS_VERSION,
    SCHEMA_VERSION,
    environment_info,
    git_info,
    validate_report,
    write_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "eval" / "fixtures" / "smoke_v1.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "results"

EXIT_OK, EXIT_UNFROZEN, EXIT_SCHEMA, EXIT_MODEL = 0, 2, 3, 4

SMOKE_BANNER = """
==========================================================================
 SMOKE FIXTURE - NOT A BENCHMARK. Hand-written pipeline check only.
 Never quote these numbers as model performance.
==========================================================================
"""


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_benchmark",
        description="BankGuard frozen evaluation harness",
    )
    parser.add_argument("--model", required=True, help=f"one of: {', '.join(available_models())}")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--warmup", type=int, default=10, help="untimed warmup calls (default 10)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="run even if the dataset manifest is missing or mismatched (report marks frozen=false)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 0 or args.bootstrap_resamples < 0:
        print("error: --warmup and --bootstrap-resamples must be >= 0", file=sys.stderr)
        return EXIT_MODEL
    if args.model not in available_models():
        print(
            f"error: unknown model {args.model!r}; available: {available_models()}", file=sys.stderr
        )
        return EXIT_MODEL

    try:
        dataset = load_frozen_dataset(args.dataset, allow_unfrozen=args.allow_unfrozen)
    except FrozenDatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNFROZEN
    samples = dataset.samples
    if dataset.kind == "smoke_fixture":
        print(SMOKE_BANNER, file=sys.stderr)

    adapter = create_adapter(args.model)
    predictions: list[Prediction] = []
    latencies_ns: list[int] = []
    try:
        for i in range(args.warmup):
            adapter.predict(samples[i % len(samples)])
        for sample in samples:
            pred, elapsed = timed_call(adapter.predict, sample)
            if not isinstance(pred, Prediction):
                raise TypeError(
                    f"{args.model}.predict returned {type(pred).__name__}, not Prediction"
                )
            predictions.append(pred)
            latencies_ns.append(elapsed)
        description = adapter.describe()
    finally:
        adapter.close()

    y_true = [s.label_id for s in samples]
    y_pred = [int(p.label) for p in predictions]
    metrics, warnings = evaluate_predictions(
        y_true,
        y_pred,
        [s.is_hard_benign for s in samples],
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    if dataset.kind == "smoke_fixture":
        warnings.insert(0, "SMOKE FIXTURE: pipeline check only, not a benchmark result")
    if not dataset.frozen:
        warnings.insert(0, "dataset is NOT frozen (--allow-unfrozen); results are not comparable")

    now = dt.datetime.now(dt.UTC)
    run_id = uuid.uuid4().hex
    label_counts = {name: 0 for name in metrics["per_class"]}
    for s in samples:
        label_counts[s.label_name] += 1
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "harness_version": HARNESS_VERSION,
        "run_id": run_id,
        "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_info(REPO_ROOT),
        "model": {"name": args.model, "description": description},
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "kind": dataset.kind,
            "path": _display_path(dataset.path),
            "sha256_lf_normalized": dataset.sha256,
            "frozen": dataset.frozen,
            "n_samples": len(samples),
            "label_counts": label_counts,
            "n_hard_benign": sum(s.is_hard_benign for s in samples),
        },
        "config": {
            "warmup": args.warmup,
            "seed": args.seed,
            "bootstrap_resamples": args.bootstrap_resamples,
            "ci_level": 0.95,
            "save_predictions": args.save_predictions,
        },
        "metrics": metrics,
        "latency_ms": summarize_latencies_ns(latencies_ns, args.warmup),
        "environment": environment_info(),
        "warnings": warnings,
    }

    try:
        validate_report(report)
    except jsonschema.ValidationError as exc:
        print(
            f"error: report failed schema validation: {exc.message} at {list(exc.absolute_path)}",
            file=sys.stderr,
        )
        return EXIT_SCHEMA

    stem = f"{args.model}__{dataset.dataset_id}__{now.strftime('%Y%m%dT%H%M%SZ')}_{run_id[:8]}"
    out_path = write_report(report, args.out_dir / f"{stem}.json")
    if args.save_predictions:
        pred_path = args.out_dir / f"{stem}.predictions.jsonl"
        with pred_path.open("w", encoding="utf-8", newline="\n") as fh:
            for s, p, ns in zip(samples, predictions, latencies_ns, strict=True):
                row = {
                    "sample_id": s.sample_id,
                    "true": s.label_name,
                    "pred": p.label.name,
                    "probs": list(p.probs) if p.probs is not None else None,
                    "is_hard_benign": s.is_hard_benign,
                    "latency_ms": ns / 1e6,
                    "extra": dict(p.extra),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    m, lat = metrics, report["latency_ms"]
    hb = m["hard_benign_fpr"]
    frozen_txt = "frozen" if dataset.frozen else "UNFROZEN"
    print(
        f"BankGuard harness v{HARNESS_VERSION} | model={args.model} | dataset={dataset.dataset_id} ({dataset.kind}, n={len(samples)}, {frozen_txt})"
    )
    ci = m["safety_macro_f1_ci95"]
    ci_txt = f"[95% CI {ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""
    print(f"  Safety Macro-F1   : {_fmt(m['safety_macro_f1'])} {ci_txt}")
    print(f"  Binary unsafe F1  : {_fmt(m['binary_unsafe']['f1'])}")
    print(f"  Hard-Benign FPR   : {_fmt(hb['rate'])} ({hb['numerator']}/{hb['n']})")
    print(f"  Overall Benign FPR: {_fmt(m['overall_benign_fpr']['rate'])}")
    for name, stat in m["per_category_recall"].items():
        print(f"  Recall {name:<24}: {_fmt(stat['rate'])} ({stat['numerator']}/{stat['n']})")
    print(
        f"  Latency ms        : P50 {lat['p50']:.4f} | P95 {lat['p95']:.4f} | P99 {lat['p99']:.4f}"
    )
    print(f"  Report            : {_display_path(out_path)}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
