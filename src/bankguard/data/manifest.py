"""Committed split manifests: the CI-verifiable record of a frozen, leakage-audited dataset.

Raw data is licensed upstream and is not committed. A manifest stores per-record canonical
hashes and template IDs, plus a summary of the full MinHash + embedding audit that ran when the
dataset was frozen. CI recomputes the cheap checks (hash/template overlap) from the manifest
and verifies that the recorded expensive checks were clean and used today's thresholds.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bankguard.data import dedup


class SplitRecordEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    split: str
    canonical_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    label_id: int = Field(ge=0, le=4)
    template_id: str | None = None


class LeakageCheckSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cross_split_jaccard_threshold: float
    cosine_same_label_threshold: float
    cosine_cross_label_threshold: float
    minhash_num_perm: int
    embedding_model: str | None
    collisions_by_kind: dict[str, int]
    checked_utc: str


class SplitManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal[1]
    dataset_id: str
    created_utc: str
    records: tuple[SplitRecordEntry, ...]
    leakage_check: LeakageCheckSummary


def verify_split_manifest(manifest: SplitManifest) -> list[str]:
    """Return human-readable problems. An empty list means the manifest passes the gate."""
    problems: list[str] = []
    records = manifest.records

    dupes = [sid for sid, n in Counter(r.sample_id for r in records).items() if n > 1]
    if dupes:
        problems.append(f"duplicate sample_ids: {sorted(dupes)[:10]}")

    test = [r for r in records if dedup.is_test_split(r.split)]
    rest = [r for r in records if not dedup.is_test_split(r.split)]
    if not test:
        problems.append("manifest has no test/test_* records")

    test_hashes = {r.canonical_sha256 for r in test}
    hash_hits = sorted(r.sample_id for r in rest if r.canonical_sha256 in test_hashes)
    if hash_hits:
        problems.append(
            f"{len(hash_hits)} train/val records share a canonical hash with test: {hash_hits[:10]}"
        )

    test_templates = {r.template_id for r in test if r.template_id is not None}
    tmpl_hits = sorted(r.sample_id for r in rest if r.template_id in test_templates)
    if tmpl_hits:
        problems.append(
            f"{len(tmpl_hits)} train/val records share a template_id with test: {tmpl_hits[:10]}"
        )

    lc = manifest.leakage_check
    # A higher similarity threshold is laxer (it flags fewer pairs), so it is rejected.
    if lc.cross_split_jaccard_threshold > dedup.CROSS_SPLIT_JACCARD_THRESHOLD:
        problems.append(
            f"Jaccard threshold {lc.cross_split_jaccard_threshold} laxer than {dedup.CROSS_SPLIT_JACCARD_THRESHOLD}"
        )
    if lc.cosine_same_label_threshold > dedup.COSINE_SAME_LABEL_THRESHOLD:
        problems.append(
            f"same-label cosine threshold {lc.cosine_same_label_threshold} laxer than {dedup.COSINE_SAME_LABEL_THRESHOLD}"
        )
    if lc.cosine_cross_label_threshold > dedup.COSINE_CROSS_LABEL_THRESHOLD:
        problems.append(
            f"cross-label cosine threshold {lc.cosine_cross_label_threshold} laxer than {dedup.COSINE_CROSS_LABEL_THRESHOLD}"
        )
    if lc.minhash_num_perm < dedup.MINHASH_NUM_PERM:
        problems.append(f"minhash_num_perm {lc.minhash_num_perm} < {dedup.MINHASH_NUM_PERM}")
    if lc.embedding_model is None:
        problems.append("semantic (embedding) leakage stage was not run")
    missing_kinds = [k for k in dedup.COLLISION_KINDS if k not in lc.collisions_by_kind]
    if missing_kinds:
        problems.append(f"leakage summary missing detector results: {missing_kinds}")
    dirty = {k: v for k, v in lc.collisions_by_kind.items() if v != 0}
    if dirty:
        problems.append(f"recorded leakage audit was not clean: {dirty}")
    return problems
