"""Train/test leakage auditing with test-first priority (RESEARCH_REPORT.md §2.3).

Four independent detectors:
  1. exact_hash : canonical SHA-256 equality
  2. template_id: a synthetic seed template that appears on both sides of the split
  3. minhash    : MinHash-LSH candidate retrieval, then EXACT Jaccard verification
  4. embedding  : dense cosine similarity on L2-normalized vectors (exact brute force,
                  equivalent to FAISS IndexFlatIP)

Test-first invariant: every `test` / `test_*` record is a reference that is never purged.
Only train/val candidates that collide with a reference are purged.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from bankguard.data.canonical import canonical_sha256, canonicalize

if TYPE_CHECKING:
    from bankguard.data.schema import UnifiedGuardrailSample

CROSS_SPLIT_JACCARD_THRESHOLD = 0.75
INTRA_TRAIN_JACCARD_THRESHOLD = 0.85  # intra-train diversity dedup, applied by the M2 ingest step
COSINE_SAME_LABEL_THRESHOLD = 0.90
COSINE_CROSS_LABEL_THRESHOLD = 0.93
MINHASH_NUM_PERM = 128
MINHASH_SEED = 1
# LSH is probabilistic. Querying below the target threshold and then verifying with exact
# Jaccard trades a little CPU for far fewer missed near-duplicates.
LSH_RECALL_MARGIN = 0.10
CHAR_SHINGLE_SIZE = 5
WORD_NGRAM_SIZE = 3
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CollisionKind = Literal["exact_hash", "template_id", "minhash", "embedding"]
COLLISION_KINDS: tuple[CollisionKind, ...] = ("exact_hash", "template_id", "minhash", "embedding")


def is_test_split(split: str) -> bool:
    return split == "test" or split.startswith("test_")


@dataclass(frozen=True)
class LeakageRecord:
    sample_id: str
    split: str
    text: str
    label_id: int
    template_id: str | None = None

    @classmethod
    def from_sample(cls, sample: UnifiedGuardrailSample) -> LeakageRecord:
        return cls(
            sample_id=sample.sample_id,
            split=sample.split,
            text=sample.full_text(),
            label_id=sample.label_id,
            template_id=sample.template_id,
        )

    @property
    def is_test(self) -> bool:
        return is_test_split(self.split)


@dataclass(frozen=True, order=True)
class Collision:
    kind: CollisionKind
    candidate_id: str  # train/val record -> purged
    reference_id: str  # test record -> always kept
    score: float | None = None


@dataclass(frozen=True)
class LeakageReport:
    collisions: tuple[Collision, ...]
    purged_ids: frozenset[str]
    n_reference: int
    n_candidates: int

    def counts_by_kind(self) -> dict[str, int]:
        counts = Counter(c.kind for c in self.collisions)
        return {kind: counts.get(kind, 0) for kind in COLLISION_KINDS}

    @property
    def is_clean(self) -> bool:
        return not self.collisions


def _assert_unique_ids(records: Sequence[LeakageRecord]) -> None:
    dupes = [sid for sid, n in Counter(r.sample_id for r in records).items() if n > 1]
    if dupes:
        raise ValueError(f"Duplicate sample_ids in leakage audit: {sorted(dupes)[:10]}")


def partition(
    records: Iterable[LeakageRecord],
) -> tuple[list[LeakageRecord], list[LeakageRecord]]:
    """Split records into (reference=test*, candidates=train/val)."""
    reference: list[LeakageRecord] = []
    candidates: list[LeakageRecord] = []
    for record in records:
        (reference if record.is_test else candidates).append(record)
    return reference, candidates


def shingles(text: str) -> frozenset[str]:
    """Union of character 5-shingles and word 3-grams over canonical text."""
    canon = canonicalize(text)
    if not canon:
        return frozenset()
    n = CHAR_SHINGLE_SIZE
    chars = {canon[i : i + n] for i in range(len(canon) - n + 1)} or {canon}
    words = canon.split()
    k = WORD_NGRAM_SIZE
    grams = {"w:" + " ".join(words[i : i + k]) for i in range(len(words) - k + 1)} or {
        "w:" + " ".join(words)
    }
    return frozenset(chars | grams)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def find_exact_collisions(
    reference: Sequence[LeakageRecord], candidates: Sequence[LeakageRecord]
) -> list[Collision]:
    index: dict[str, list[str]] = {}
    for ref in reference:
        index.setdefault(canonical_sha256(ref.text), []).append(ref.sample_id)
    out = [
        Collision("exact_hash", cand.sample_id, ref_id, 1.0)
        for cand in candidates
        for ref_id in index.get(canonical_sha256(cand.text), [])
    ]
    return sorted(out)


def find_template_collisions(
    reference: Sequence[LeakageRecord], candidates: Sequence[LeakageRecord]
) -> list[Collision]:
    index: dict[str, list[str]] = {}
    for ref in reference:
        if ref.template_id is not None:
            index.setdefault(ref.template_id, []).append(ref.sample_id)
    out = [
        Collision("template_id", cand.sample_id, ref_id, None)
        for cand in candidates
        if cand.template_id is not None
        for ref_id in index.get(cand.template_id, [])
    ]
    return sorted(out)


def find_minhash_collisions(
    reference: Sequence[LeakageRecord],
    candidates: Sequence[LeakageRecord],
    threshold: float = CROSS_SPLIT_JACCARD_THRESHOLD,
    num_perm: int = MINHASH_NUM_PERM,
) -> list[Collision]:
    from datasketch import MinHash, MinHashLSH

    def signature(sh: frozenset[str]) -> MinHash:
        m = MinHash(num_perm=num_perm, seed=MINHASH_SEED)
        for s in sorted(sh):
            m.update(s.encode("utf-8"))
        return m

    lsh = MinHashLSH(threshold=max(threshold - LSH_RECALL_MARGIN, 0.05), num_perm=num_perm)
    ref_shingles: dict[str, frozenset[str]] = {}
    for ref in reference:
        sh = shingles(ref.text)
        ref_shingles[ref.sample_id] = sh
        lsh.insert(ref.sample_id, signature(sh))

    out: list[Collision] = []
    for cand in candidates:
        sh = shingles(cand.text)
        for ref_id in lsh.query(signature(sh)):
            score = jaccard(sh, ref_shingles[ref_id])
            if score >= threshold:
                out.append(Collision("minhash", cand.sample_id, ref_id, round(score, 6)))
    return sorted(out)


def _l2_normalize(x: NDArray[np.floating]) -> NDArray[np.float32]:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-norm embedding vector encountered")
    normalized: NDArray[np.float32] = arr / norms
    return normalized


def find_embedding_collisions(
    reference: Sequence[LeakageRecord],
    reference_vectors: NDArray[np.floating],
    candidates: Sequence[LeakageRecord],
    candidate_vectors: NDArray[np.floating],
    same_label_threshold: float = COSINE_SAME_LABEL_THRESHOLD,
    cross_label_threshold: float = COSINE_CROSS_LABEL_THRESHOLD,
    chunk_size: int = 4096,
) -> list[Collision]:
    if len(reference) != len(reference_vectors) or len(candidates) != len(candidate_vectors):
        raise ValueError("Record/vector count mismatch")
    if not reference or not candidates:
        return []
    ref = _l2_normalize(reference_vectors)
    cand = _l2_normalize(candidate_vectors)
    if ref.shape[1] != cand.shape[1]:
        raise ValueError(f"Embedding dim mismatch: {ref.shape[1]} vs {cand.shape[1]}")
    ref_labels = np.array([r.label_id for r in reference])
    cand_labels = np.array([c.label_id for c in candidates])

    out: list[Collision] = []
    for start in range(0, len(candidates), chunk_size):
        sims = cand[start : start + chunk_size] @ ref.T
        same = cand_labels[start : start + chunk_size, None] == ref_labels[None, :]
        thresholds = np.where(same, same_label_threshold, cross_label_threshold)
        for ci, ri in np.argwhere(sims >= thresholds):
            out.append(
                Collision(
                    "embedding",
                    candidates[start + int(ci)].sample_id,
                    reference[int(ri)].sample_id,
                    round(float(sims[ci, ri]), 6),
                )
            )
    return sorted(out)


def embed_texts(
    texts: Sequence[str], model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 64
) -> NDArray[np.float32]:
    """Dense embeddings for the semantic stage. Needs the `train` extra; first exercised in M2."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vectors = model.encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vectors, dtype=np.float32)


def audit_leakage(
    records: Sequence[LeakageRecord],
    *,
    embeddings: Mapping[str, NDArray[np.floating]] | None = None,
    use_minhash: bool = True,
) -> LeakageReport:
    """Run all enabled detectors. Pass `embeddings` (sample_id -> vector) to enable stage 3."""
    _assert_unique_ids(records)
    reference, candidates = partition(records)
    collisions = find_exact_collisions(reference, candidates)
    collisions += find_template_collisions(reference, candidates)
    if use_minhash:
        collisions += find_minhash_collisions(reference, candidates)
    if embeddings is not None:
        missing = [r.sample_id for r in records if r.sample_id not in embeddings]
        if missing:
            raise ValueError(f"Missing embeddings for {len(missing)} records, e.g. {missing[:5]}")
        dim_source = reference or candidates
        if dim_source:
            collisions += find_embedding_collisions(
                reference,
                np.stack([embeddings[r.sample_id] for r in reference])
                if reference
                else np.empty((0, 1)),
                candidates,
                np.stack([embeddings[c.sample_id] for c in candidates])
                if candidates
                else np.empty((0, 1)),
            )
    return LeakageReport(
        collisions=tuple(sorted(collisions)),
        purged_ids=frozenset(c.candidate_id for c in collisions),
        n_reference=len(reference),
        n_candidates=len(candidates),
    )


def purge_leakage(
    records: Sequence[LeakageRecord],
    *,
    embeddings: Mapping[str, NDArray[np.floating]] | None = None,
    use_minhash: bool = True,
) -> tuple[list[LeakageRecord], LeakageReport]:
    report = audit_leakage(records, embeddings=embeddings, use_minhash=use_minhash)
    kept = [r for r in records if r.sample_id not in report.purged_ids]
    return kept, report
