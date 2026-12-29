"""Frozen evaluation datasets: JSONL of `UnifiedGuardrailSample` plus an adjacent manifest.

A dataset counts as frozen when `<stem>.manifest.json` exists and its LF-normalized SHA-256,
sample count, label counts, and hard-benign count all match the file. Hashing LF-normalized
bytes keeps the digest stable across Windows (CRLF) and Linux checkouts.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import LABEL_NAMES

MANIFEST_SUFFIX = ".manifest.json"
DatasetKind = Literal["smoke_fixture", "benchmark"]


class FrozenDatasetError(RuntimeError):
    """The dataset is missing a manifest or does not match it."""


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal[1] = 1
    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    kind: DatasetKind
    file: str
    sha256_lf_normalized: str = Field(pattern=r"^[a-f0-9]{64}$")
    n_samples: int = Field(ge=1)
    label_counts: dict[str, int]
    n_hard_benign: int = Field(ge=0)
    frozen_utc: str
    description: str = ""


@dataclass(frozen=True)
class LoadedDataset:
    samples: tuple[UnifiedGuardrailSample, ...]
    path: Path
    sha256: str
    dataset_id: str
    kind: DatasetKind | Literal["unfrozen"]
    frozen: bool
    manifest: DatasetManifest | None


def file_sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest_path_for(path: Path) -> Path:
    return path.with_name(path.stem + MANIFEST_SUFFIX)


def load_samples(path: Path) -> list[UnifiedGuardrailSample]:
    samples: list[UnifiedGuardrailSample] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                samples.append(UnifiedGuardrailSample.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path}:{lineno}: invalid sample\n{exc}") from exc
    if not samples:
        raise ValueError(f"{path}: dataset is empty")
    dupes = [sid for sid, n in Counter(s.sample_id for s in samples).items() if n > 1]
    if dupes:
        raise ValueError(f"{path}: duplicate sample_ids {sorted(dupes)[:10]}")
    return samples


def summarize(samples: list[UnifiedGuardrailSample]) -> tuple[dict[str, int], int]:
    counts: Counter[str] = Counter(s.label_name for s in samples)
    label_counts = {name: counts.get(name, 0) for name in LABEL_NAMES}
    return label_counts, sum(s.is_hard_benign for s in samples)


def build_manifest(
    path: Path, dataset_id: str, kind: DatasetKind, description: str = ""
) -> DatasetManifest:
    samples = load_samples(path)
    label_counts, n_hb = summarize(samples)
    return DatasetManifest(
        dataset_id=dataset_id,
        kind=kind,
        file=path.name,
        sha256_lf_normalized=file_sha256_lf(path),
        n_samples=len(samples),
        label_counts=label_counts,
        n_hard_benign=n_hb,
        frozen_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        description=description,
    )


def load_frozen_dataset(path: Path, *, allow_unfrozen: bool = False) -> LoadedDataset:
    samples = load_samples(path)
    sha = file_sha256_lf(path)
    label_counts, n_hb = summarize(samples)
    mpath = manifest_path_for(path)
    problems: list[str] = []
    manifest: DatasetManifest | None = None
    if not mpath.exists():
        problems.append(f"no manifest at {mpath} (freeze with: python -m eval.freeze {path} ...)")
    else:
        manifest = DatasetManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        if manifest.file != path.name:
            problems.append(f"manifest is for {manifest.file!r}, not {path.name!r}")
        if manifest.sha256_lf_normalized != sha:
            problems.append(
                f"sha256 mismatch: manifest {manifest.sha256_lf_normalized[:12]}... vs file {sha[:12]}..."
            )
        if manifest.n_samples != len(samples):
            problems.append(
                f"n_samples mismatch: manifest {manifest.n_samples} vs file {len(samples)}"
            )
        if manifest.label_counts != label_counts:
            problems.append(
                f"label_counts mismatch: manifest {manifest.label_counts} vs file {label_counts}"
            )
        if manifest.n_hard_benign != n_hb:
            problems.append(
                f"n_hard_benign mismatch: manifest {manifest.n_hard_benign} vs file {n_hb}"
            )

    if problems and not allow_unfrozen:
        raise FrozenDatasetError("Dataset is not frozen:\n  - " + "\n  - ".join(problems))
    frozen = not problems
    return LoadedDataset(
        samples=tuple(samples),
        path=path,
        sha256=sha,
        dataset_id=manifest.dataset_id if (manifest and frozen) else path.stem,
        kind=manifest.kind if (manifest and frozen) else "unfrozen",
        frozen=frozen,
        manifest=manifest if frozen else None,
    )
