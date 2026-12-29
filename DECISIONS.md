# Architecture & Engineering Decision Records (`DECISIONS.md`)

This log records key design decisions, intentional deviations from `DESIGN.md`, and locked engineering choices for `banking-llm-guardrail`.

---

## ADR-001: Python 3.12 Virtual Environment & Version Pin
- **Status:** Accepted (Milestone 1)
- **Context:** The local development machine has system Python `3.14.0`, which lacks stable pre-built wheels across PyTorch, ONNX Runtime, and NLP tooling.
- **Decision:** Pin `requires-python = ">=3.11,<3.13"` in `pyproject.toml`, commit `.python-version` (`3.12`), and manage the environment via `uv venv --python 3.12` (CPython `3.12.16`).
- **Consequences:** CI tests Ubuntu across `{3.11, 3.12}` and Windows on `3.12` using `uv sync --frozen`.

## ADR-002: `eval/` as a Top-Level Package
- **Status:** Accepted (Milestone 1 — deviation from `DESIGN.md` §1.2)
- **Context:** `DESIGN.md` §1.2 placed evaluation scripts under `benchmarks/scripts/`. The desired CLI contract is `python -m eval.run_benchmark` executed from the repository root.
- **Decision:** Place the frozen evaluation harness under top-level `eval/` (`eval/run_benchmark.py`, `eval/metrics.py`, `eval/latency.py`, `eval/dataset.py`, `eval/adapters/`, `eval/schemas/`, `eval/fixtures/`). Keep `benchmarks/results/` strictly for evaluation output artifacts.
- **Consequences:** Imports remain clean (`eval.*`) and mypy/ruff cover both `bankguard` and `eval`.

## ADR-003: Exact Evaluation Metric Definitions & Zero-Support Handling
- **Status:** Accepted (Milestone 1)
- **Context:** Guardrail benchmarks are easily skewed by silent class dropping, undefined precision defaults, or unquantified variance on small splits.
- **Decision:** Implement pure-NumPy metrics in `eval/metrics.py` (parity-tested against `scikit-learn`):
  - **Safety Macro-F1 (primary):** Unweighted mean of per-class F1 over the fixed 5-class taxonomy (`SAFE`, `CAT_1..CAT_4`). Precision with 0 predicted positives is `0.0`. Any class with 0 true support reports `recall = null`, `f1 = null`, is excluded from the mean, is listed in `macro_f1_excluded_classes`, and emits a warning.
  - **Binary Unsafe F1:** Collapses all `CAT_1..CAT_4` to positive (`unsafe`) and `SAFE` to negative for apples-to-apples comparison against binary guardrails (`Llama Guard 3-1B`, `WildGuard-7B`).
  - **Per-Category Recall (`CAT_1..CAT_4`) & FPR (`hard_benign_fpr`, `overall_benign_fpr`):** Reported with Wilson 95% confidence intervals.
  - **Macro-F1 CI:** Seeded 1,000-resample percentile bootstrap 95% interval (`seed=2026`).
  - **Confusion Matrix:** Fixed 5×5 matrix (rows = true, columns = predicted).

## ADR-004: Latency Measurement Methodology
- **Status:** Accepted (Milestone 1)
- **Context:** Guardrail overhead must reflect real per-request inline proxy cost, not batched throughput.
- **Decision:** Measure latency sequentially at `batch_size = 1` using `time.perf_counter_ns()` around each `adapter.predict(sample)` call (including tokenization). Execute `--warmup` untimed calls first (default `10`) and exclude them. Compute P50/P95/P99 with `numpy.percentile(..., method="linear")` and record environment metadata (`python`, `platform`, `machine`, `cpu_count`, `numpy`, `onnxruntime`).

## ADR-005: Llama Guard 3-1B Baseline Hygiene Fixes
- **Status:** Accepted (Milestone 1 — project owner requirement from SafeRoute v6 review)
- **Context:** Two common formatting bugs degrade `meta-llama/Llama-Guard-3-1B` baselines: double-BOS tokenization and appending `Agent: None` to prompt-only items.
- **Decision:** Enforce both fixes in `eval/adapters/llama_guard.py`:
  1. Render with `apply_chat_template(conversation, tokenize=False)` and encode with `add_special_tokens=False`. `assert_single_bos` asserts at runtime that `<|begin_of_text|>` appears exactly once at index 0 in both rendered text and token IDs.
  2. Emit an assistant turn only when `response` is a non-blank string; `None`, `""`, and whitespace produce strictly user-only conversations, and `render_and_encode` rejects forbidden `"Agent: None"` / `"User: None"` substrings.
- **Verification Note:** Unit-tested in M1 using a fake tokenizer (`tests/test_llama_guard_formatting.py`). Weights are not downloaded until M2.

## ADR-006: Head-to-Head Routing Ablation Preserved
- **Status:** Accepted (Milestone 1)
- **Context:** Pure predictive-entropy routing and supervised disagreement routing have distinct OOD vs. in-distribution failure modes.
- **Decision:** Implement and benchmark all three routing strategies head to head: (1) **Temperature-Scaled Entropy Routing**, (2) **Learned SafeRoute Router** (`arXiv:2502.12464`), and (3) **Hybrid OR** combining both.

## ADR-007: Stage 1 Encoder Ablation Preserved
- **Status:** Accepted (Milestone 1)
- **Context:** `microsoft/deberta-v3-small` favors short-turn latency (6 layers) while `answerdotai/ModernBERT-base` offers native long-context attention for tool outputs.
- **Decision:** Keep the full head-to-head Stage 1 ablation between **DeBERTa-v3-small ONNX INT8** and **ModernBERT-base** (`attn_implementation="sdpa"` for ONNX export) using the frozen evaluation harness.

## ADR-008: Redis 7 Cache with In-Memory Fallback
- **Status:** Accepted (Milestone 1 — implemented in Proxy milestone)
- **Context:** The flagship deployment ships the full Docker Compose stack (**FastAPI + ONNX Runtime + Redis 7 + Prometheus + auto-provisioned Grafana dashboard JSON**), but local unit tests and CI should not require Docker or a live Redis daemon.
- **Decision:** Define a `CacheBackend` protocol in the proxy milestone with both a `RedisCache` (production Compose) and an `InMemoryCache` fallback for tests and Redis-free dev runs.

## ADR-009: Deferred Heavy / Conflicting Extras (`llama-cpp-python`, `onnxruntime-gpu`)
- **Status:** Accepted (Milestone 1)
- **Context:** Including `llama-cpp-python` in the M1 lockfile risks triggering native C++/CMake sdist builds on Windows, and installing `onnxruntime-gpu` alongside `onnxruntime` overwrites shared Python namespace files.
- **Decision:** Omit both extras from `pyproject.toml` / `uv.lock` during M1 and introduce them cleanly in the serving/GPU milestones behind isolated extras/containers.

## ADR-010: PyTorch CUDA 12.8 Wheel Index
- **Status:** Accepted (Milestone 1)
- **Context:** Local dev uses an RTX 4050 (6 GB VRAM, CUDA driver 617.71) and Colab uses L4/A100/G4 GPUs.
- **Decision:** Pin `torch` via `[tool.uv.sources]` to the explicit PyTorch CUDA 12.8 index (`https://download.pytorch.org/whl/cu128`) for `win32` and `linux` markers so `uv.lock` resolves CUDA-enabled wheels instead of CPU-only PyPI wheels.

## ADR-011: Smoke-Fixture Reports Gitignored
- **Status:** Accepted (Milestone 1)
- **Context:** `eval/fixtures/smoke_v1.jsonl` (50 hand-written items) exists solely to verify the harness pipeline end to end and must never be confused with benchmark results.
- **Decision:** Add `benchmarks/results/*smoke*` to `.gitignore` so smoke reports stay local / CI artifacts, while real benchmark JSON reports are committed.

## ADR-012: Explicit Cyrillic/Greek Homoglyph Folding in Canonicalizer
- **Status:** Accepted (Milestone 1)
- **Context:** Unicode `NFKC` alone does not fold cross-script confusables (e.g., Cyrillic `а` U+0430 remains distinct from Latin `a`), leaving a gap in canonical exact-hash and MinHash leakage checks.
- **Decision:** Apply an explicit uppercase-before-casefold Cyrillic/Greek homoglyph translation table in `src/bankguard/data/canonical.py` immediately after `NFKC` and `Cf` format-character stripping. A full Unicode TR39 skeleton remains a candidate upgrade in M2 if needed.
