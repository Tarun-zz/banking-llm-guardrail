"""Benchmark report assembly, JSON Schema validation, and writing."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

SCHEMA_VERSION = "bankguard.benchmark_report.v1"
HARNESS_VERSION = "1.0.0"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "benchmark_report_v1.schema.json"


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(repo_root: Path) -> dict[str, Any]:
    commit = _git(["rev-parse", "HEAD"], repo_root)
    status = _git(["status", "--porcelain"], repo_root)
    return {"commit": commit, "dirty": (bool(status) if status is not None else None)}


def environment_info() -> dict[str, Any]:
    try:
        import onnxruntime

        ort_version: str | None = onnxruntime.__version__
    except ImportError:  # pragma: no cover - core dependency
        ort_version = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "onnxruntime": ort_version,
        "executable": Path(sys.executable).name,
    }


def load_schema() -> dict[str, Any]:
    schema: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return schema


def validate_report(report: dict[str, Any]) -> None:
    """Raise `jsonschema.ValidationError` if the report violates the v1 schema."""
    schema = load_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(report)


def write_report(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8", newline="\n")
    return path
