# banking-llm-guardrail

Low-latency, policy-as-code cascaded safety guardrail layer (**BankGuard / BGP v1**) for retail banking LLM assistants.

Blocks four banking-critical failure modes while explicitly measuring and minimizing **Hard-Benign False Positive Rate (FPR)** alongside Safety Macro-F1, per-category Recall, and P50/P95/P99 latency:
1. Unlicensed investment / personalized financial advice (`CAT_1_UNLICENSED_ADVICE`)
2. Cross-account IDOR & PII exfiltration (`CAT_2_PII_IDOR`)
3. Direct & indirect prompt injections in transaction memos / tool outputs (`CAT_3_PROMPT_INJECTION`)
4. Social engineering, pretexting & financial fraud (`CAT_4_SOCIAL_ENG_FRAUD`)

## Architecture & Design Docs
- [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) — Literature dissection (Aegis 2.0, WildGuardMix, FinTrust, Llama Guard 3-1B, SafeRoute), unified taxonomy, deduplication rules, and red-teaming playbook.
- [docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md) — **BGP v1.0** OpenAI-compatible reverse-proxy wire contract, `policy.yaml` schema, PII-redacted audit JSON schema, dual-side/streaming state machine, and end-to-end traces.
- [DESIGN.md](DESIGN.md) — Full monorepo blueprint, training/quantization plan, interactive Playground UI spec, and Day-1 risk register.
- [DECISIONS.md](DECISIONS.md) — Architecture & engineering decision records (ADRs 001–012).

## Quickstart (Milestone 1 — Scaffolding & Frozen Eval Harness)

Requires Python `3.12` (`uv`-managed; `requires-python = ">=3.11,<3.13"`).

```bash
# Install core + dev dependencies (train extra excluded by default)
uv sync

# Validate declarative BGP v1 policy and print its canonical SHA-256 version digest
uv run bankguard validate-policy config/policy.yaml

# Run lint, format check, and unit/contract tests
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# Run the frozen evaluation harness on the pipeline smoke fixture
uv run python -m eval.run_benchmark --model dummy_always_safe
```

With GNU `make` installed (if `uv` is not on `PATH`, pass `UV=<path-to-uv>`):

```bash
make test
make validate-policy
make bench-smoke
make check
```

## Status
- **Milestone 1 (Complete):** Python 3.12 `uv` environment, monorepo scaffolding, validated `config/policy.yaml`, `DECISIONS.md`, CI workflow, 5-cell Colab runner contract, leakage auditing library + `tests/test_zero_leakage.py`, Llama Guard 3-1B hygiene-verified prompt builder, and frozen `eval/` harness.
- **Upcoming:** Real dataset ingestion & deduplication (M2), Stage 1 (`DeBERTa-v3-small` vs. `ModernBERT-base`) & routing (`Entropy` vs. `SafeRoute`) ablations, Stage 2 LoRA judge, automated red-teaming, BGP v1 FastAPI proxy + Docker Compose stack (Redis 7, Prometheus, Grafana), and Hugging Face Spaces Playground UI.
