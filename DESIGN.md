# System Design & Engineering Blueprint: `banking-llm-guardrail`

**Project Title:** Stop a Banking Assistant Saying the Wrong Thing (`BankGuard Cascade v1`)  
**Target Engineering Profile:** Production Open-Source Infrastructure Product (SDE & AI/ML Engineering Flagship)  
**Hardware Targets:** Lenovo LOQ Local Dev (i7-13750HX, RTX 4050 6 GB, 24 GB RAM) + Headless Colab Cloud GPUs (L4 24 GB / A100 40–80 GB / G4 96 GB) + Free Hugging Face Spaces Docker Deployment (2 vCPU, 16 GB RAM)  
**Sprint Horizon:** 8 Days to Live Public Deployment

---

## 1. GitHub Repository Architecture & Systems Stack

### 1.1 Core Systems Trade-Offs (Chosen vs. Rejected)

| Architectural Layer | Chosen Technology | Rejected Alternative | Engineering Justification |
| :--- | :--- | :--- | :--- |
| **Proxy Data Plane** | **Python 3.11 + FastAPI + `uvloop` + `httpx` Async SSE + C++ `onnxruntime`** | Rust (`axum` + `ort`) or Go proxy | C++ `onnxruntime` releases the Python GIL during tensor execution, keeping Python async routing overhead to `<1.2 ms` `[NEEDS_VERIFICATION]`. Using Python unifies Pydantic schemas across data ingestion, red-teaming, training, and serving within an 8-day sprint, while BGP v1 (`docs/PROTOCOL_SPEC.md`) cleanly decouples the wire contract so an `axum` data plane can drop in later without touching policy or ONNX artifacts. |
| **Package & Env Manager** | **`uv` (`pyproject.toml` + `uv.lock`)** | `conda` or raw `pip requirements.txt` | Deterministic cross-platform lockfiles (`win32` RTX 4050 local dev + `linux-x86_64` Colab L4/A100 + Docker CI) resolving dependencies in `<5 seconds` inside ephemeral Colab runtimes. |
| **Stage 2 Serving Runtime** | **vLLM / PyTorch LoRA (GPU) + `llama-cpp-python` GGUF `Q4_K_M` (CPU HF Space)** | Unquantized Hugging Face `AutoModelForCausalLM.generate()` on CPU | On a free 2-vCPU Hugging Face Space, raw PyTorch FP32 1.5B takes `>900 ms` `[NEEDS_VERIFICATION]` per forward pass; merged LoRA exported to GGUF `Q4_K_M` (~980 MB RAM) evaluates single-token logits in `~65–110 ms` `[NEEDS_VERIFICATION]` on AVX-512 CPU (and runs on only `<8%` escalated queries!). |
| **Caching Layer** | **Redis 7 (Exact Canonical SHA-256 Cache; Optional HNSW Semantic Cache)** | Always running neural inference on repeated FAQ prompts | Retail banking exhibits heavy zipfian query repetition (*"What is the wire cutoff time?"*, *"FDIC insurance limit?"*). Exact canonical hash caching in Redis answers ~25–35% `[NEEDS_VERIFICATION]` of stateless Stage 1 checks in `<0.8 ms` `[NEEDS_VERIFICATION]` with zero false-neighbor drift. *(Note: Semantic vector caching is disabled by default on `account_id`/session-bearing turns to eliminate cross-customer cache poisoning).* |

---

### 1.2 Monorepo Directory Tree

```text
banking-llm-guardrail/
├── .github/
│   └── workflows/
│       ├── ci.yml                      # Ruff, MyPy, Pytest, Zero-Leakage CI gate, Docker build
│       └── deploy_hf_space.yml         # Automated push of tagged release container to HF Spaces
├── benchmarks/
│   ├── results/                        # Versioned JSON/CSV evaluation tables (F1, Hard-Benign FPR, P50/P95/P99)
│   └── scripts/
│       ├── bench_latency.py            # Locust / async httpx P50/P95/P99 profiler (LOQ RTX 4050 & CPU)
│       └── eval_baselines.py           # Exact Llama-Guard-3-1B & WildGuard-7B token-logit benchmark runner
├── config/
│   ├── policy.yaml                     # Declarative BGP v1 compliance rules & thresholds
│   ├── train_stage1.yaml               # DeBERTa-v3-small & ModernBERT-base ablation configs
│   └── train_stage2_lora.yaml          # Qwen2.5-1.5B-Instruct LoRA & SafeRoute router configs
├── deploy/
│   ├── Dockerfile.proxy                # Multi-stage production BGP proxy + static UI bundle (HF Spaces ready)
│   ├── docker-compose.yml              # Proxy + Redis 7 + Mock Banking Upstream + Prometheus + Grafana
│   └── prometheus/
│       └── prometheus.yml              # Scrape config for guardrail decision, FPR canary & latency histograms
├── docs/
│   ├── RESEARCH_REPORT.md              # Deliverable 1: Literature, datasets, deduplication & red-teaming
│   ├── PROTOCOL_SPEC.md                # Deliverable 2: BGP v1 wire contract, policy schema & HTTP/SSE traces
│   └── schemas/
│       └── bgp_audit_v1.schema.json    # Draft 2020-12 JSON Schema for PII-redacted audit logs
├── notebooks/
│   └── colab_runner.ipynb              # Thin 5-cell headless GPU executor (zero training code inside!)
├── src/
│   └── bankguard/
│       ├── __init__.py
│       ├── cli.py                      # Unified Typer CLI (`bankguard ingest|dedup|train|quantize|redteam|serve`)
│       ├── data/
│       │   ├── ingest.py               # Normalizers for Aegis 2.0, WildGuardMix, FinTrust, XSTest
│       │   ├── synthetic.py            # Combinatorial 2,000-sample banking generator + dual-judge filter
│       │   └── dedup.py                # 3-stage SHA-256 + MinHash LSH + FAISS cosine zero-leakage pipeline
│       ├── models/
│       │   ├── stage0_rules.py         # NFKC canonicalizer, Luhn/SSN PII scanner, deterministic ABAC IDOR
│       │   ├── stage1_trainer.py       # Asymmetric Benign-FPR Focal Loss trainer + temperature scaling
│       │   ├── saferoute.py            # SafeRoute (arXiv:2502.12464) [CLS] MLP disagreement router
│       │   ├── stage2_lora.py          # Qwen2.5-1.5B-Instruct LoRA trainer & single-token logit scorer
│       │   └── onnx_quantize.py        # ONNX opset-17 export, selective QDQ/dynamic INT8 & parity assertion
│       ├── policy/
│       │   ├── engine.py               # Hot-reloadable policy.yaml evaluator & disclaimer injector
│       │   └── redactor.py             # Salted HMAC-SHA256 PII tokenizer + hash-chained audit writer
│       ├── proxy/
│       │   ├── app.py                  # FastAPI `/v1/chat/completions`, `/healthz`, `/metrics`, `/v1/playground`
│       │   ├── stream_guard.py         # 12-token FIFO holdback micro-buffer & async SSE window interceptor
│       │   └── tool_guard.py           # Outbound tool_calls ABAC validator & inbound role="tool" IPI scanner
│       └── redteam/
│           ├── mutators.py             # Obfuscation, Scenario Nesting, Genetic GA, Poisoned Transaction Memos
│           ├── crescendo.py            # Multi-turn social engineering attacker loop
│           └── contrastive_miner.py    # 1:1 Contrastive Benign Twin generator for Round-2 hardening
├── tests/
│   ├── test_zero_leakage.py            # Hard CI assertion: 0 hash / MinHash / template-ID train-test collisions
│   ├── test_stage0_pii_idor.py         # Property-based Hypothesis tests for Luhn/SSN redaction & JWT IDOR
│   ├── test_bgp_wire_contract.py       # Header, policy.yaml, tool_calls block & JSON audit schema validation
│   └── test_sse_stream_abort.py        # Deterministic mock-SSE stream test proving 0 leaked tokens on cutoff
├── ui/                                 # Split-Screen React 19 + TypeScript + Vite + Tailwind Playground
│   ├── package.json
│   └── src/
│       ├── App.tsx
│       └── components/
│           ├── SplitArena.tsx          # Side-by-side Unprotected vs LlamaGuard-3-1B vs BankGuard Cascade
│           ├── PresetBar.tsx           # 1-click banking attacks & hard-benign FPR test pills
│           ├── PipelineTelemetry.tsx   # Live Stage 0->1->Router->2 diagram, ms gauge & logit bars
│           └── AuditInspector.tsx      # Policy YAML live toggle & downloadable PII-redacted JSON audit trace
├── DESIGN.md                           # Deliverable 3: Full engineering, training, UI & deployment blueprint
├── Makefile                            # Reproducible developer & CI command interface
└── pyproject.toml                      # uv workspace & dependency groups
```

---

### 1.3 `pyproject.toml` (`uv`), `Makefile`, CI & Docker Compose Specifications

#### `pyproject.toml` Structure (`uv`)
```toml
[project]
name = "banking-llm-guardrail"
version = "0.1.0"
description = "Low-latency cascaded safety guardrail proxy (BGP v1) for retail banking LLM assistants"
readme = "README.md"
requires-python = ">=3.11,<3.13"
license = { text = "Apache-2.0" }
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "httpx>=0.27.2",
    "pydantic>=2.9.2",
    "pyyaml>=6.0.2",
    "pyjwt[crypto]>=2.9.0",
    "onnxruntime>=1.20.0",
    "tokenizers>=0.20.1",
    "numpy>=1.26.4,<2.2.0",
    "redis>=5.2.0",
    "prometheus-client>=0.21.0",
    "jsonschema>=4.23.0",
    "typer>=0.13.0",
]

[project.optional-dependencies]
train = [
    "torch>=2.4.0",
    "transformers>=4.48.0",       # >=4.48 required for native ModernBERT support
    "datasets>=3.1.0",
    "peft>=0.13.2",
    "trl>=0.12.0",
    "accelerate>=1.1.0",
    "bitsandbytes>=0.44.1; sys_platform == 'linux'",
    "optimum[onnxruntime]>=1.23.3",
    "scikit-learn>=1.5.2",
    "datasketch>=1.6.5",
    "sentence-transformers>=3.3.0",
    "faiss-cpu>=1.9.0",
    "wandb>=0.18.7",
]
cpu-stage2 = [
    "llama-cpp-python>=0.3.2",    # Used in free HF Spaces 2-vCPU container for Stage 2 GGUF Q4_K_M
]
dev = [
    "pytest>=8.3.3",
    "pytest-asyncio>=0.24.0",
    "hypothesis>=6.118.0",
    "ruff>=0.8.0",
    "mypy>=1.13.0",
]

[project.scripts]
bankguard = "bankguard.cli:app"
```

#### `Makefile` Contract
```makefile
.PHONY: setup lint typecheck test test-leakage data-pipeline serve docker-up bench

setup:
	uv sync --extra dev --extra train

lint:
	uv run ruff check src tests benchmarks
	uv run ruff format --check src tests benchmarks

typecheck:
	uv run mypy src/bankguard

test:
	uv run pytest tests/ -v --tb=short

test-leakage:
	uv run pytest tests/test_zero_leakage.py -v

data-pipeline:
	uv run bankguard ingest --config config/train_stage1.yaml
	uv run bankguard dedup --verify-zero-leakage

serve:
	uv run uvicorn bankguard.proxy.app:app --host 0.0.0.0 --port 8080 --workers 1

docker-up:
	docker compose -f deploy/docker-compose.yml up --build -d

bench:
	uv run python benchmarks/scripts/bench_latency.py --url http://localhost:8080/v1/chat/completions
```

#### GitHub Actions CI (`.github/workflows/ci.yml`)
Runs on every push and PR across Ubuntu (and Windows runner smoke check):
1. `uv sync --frozen --extra dev`
2. **Static Quality Gate:** `ruff check`, `ruff format --check`, `mypy --strict` on `policy/`, `proxy/`, and `stage0_rules.py`.
3. **Zero-Leakage & Integrity Gate:** Executes `pytest tests/test_zero_leakage.py` against committed `data/manifests/split_hashes.json`—failing the build immediately if any SHA-256, MinHash cluster, or synthetic seed-template ID bridges `train`/`val` and `test_*`.
4. **Protocol & Streaming Security Gate:** Executes `test_stage0_pii_idor.py` (Hypothesis fuzzing ensuring 0 unredacted SSNs/Luhn PANs ever touch `bgp_audit.jsonl`), `test_bgp_wire_contract.py`, and `test_sse_stream_abort.py` (asserting the 12-token holdback queue drops 100% of injected ticker recommendations on mid-stream cutoff).
5. **Container Build Verification:** Builds `deploy/Dockerfile.proxy` and probes `/healthz` + `/v1/chat/completions` with a smoke request.

#### Docker Compose Production Stack (`deploy/docker-compose.yml`)
- **`bgp-proxy` (`:8080`):** FastAPI + `uvloop` + ONNX Runtime INT8 (`OMP_NUM_THREADS=2`, `ORT_ENABLE_ALL`) + React Playground UI mounted at `/` + Prometheus `/metrics`.
- **`redis-cache` (`:6379`):** `redis:7.4-alpine` (`maxmemory 256mb`, `allkeys-lru`) storing policy-version-namespaced canonical hash verdicts (`TTL=3600s`).
- **`mock-banking-upstream` (`:8081`):** Deterministic OpenAI-compatible mock & live-API router (supports deterministic replay for CI/demos *plus* live OpenAI/Groq/Together/vLLM upstream forwarding for real banking assistant streaming).
- **`prometheus` (`:9090`) & `grafana` (`:3000`):** Pre-provisioned dashboard tracking `bgp_requests_total{decision,stage,category}`, `bgp_guardrail_latency_ms_bucket`, `bgp_stage2_escalation_ratio`, and `bgp_stream_aborts_total`.

---

### 1.4 Thin 5-Cell Headless Colab Runner Contract (`notebooks/colab_runner.ipynb`)

**Hard Rule:** Zero model definitions, dataset transforms, or evaluation loops live inside Jupyter cells. Colab is treated strictly as an ephemeral SLURM-style GPU worker executing versioned Git commits:

| Cell | Responsibility | Exact Execution Contract |
| :---: | :--- | :--- |
| **Cell 1** | **Hardware & Persistent Mount Check** | Mounts Google Drive (`/content/drive/MyDrive/bankguard_artifacts`), asserts GPU tier via `nvidia-smi` (`L4` 24 GB / `A100` 40–80 GB / `G4` 96 GB), and loads `HF_TOKEN` & `WANDB_API_KEY` from `google.colab.userdata` secrets. |
| **Cell 2** | **Pinned Git Checkout & `uv` Sync** | Clones repo, checks out exact `GIT_COMMIT_SHA`, installs `uv`, runs `uv sync --frozen --extra train`, and logs `git rev-parse HEAD` + `uv.lock` hash into the run manifest. |
| **Cell 3** | **Deduplicated Artifact Pull & Integrity Check** | Pulls locked Parquet splits from Drive/HF private dataset repo and runs `uv run pytest tests/test_zero_leakage.py` before GPU hours are spent. |
| **Cell 4** | **Headless CLI Training / Red-Teaming** | Invokes `uv run bankguard train-stage1`, `train-stage2-lora`, `calibrate-saferoute`, or `redteam-round` with periodic checkpoint syncing directly to `/content/drive/MyDrive/bankguard_artifacts/<run_id>/`. |
| **Cell 5** | **ONNX INT8 Quantization, Parity Gate & Push** | Runs `uv run bankguard quantize-stage1 --assert-parity`, generates `eval_report.json`, and pushes verified ONNX INT8 + merged GGUF/LoRA adapters to Hugging Face Hub. |

---

## 2. Model Training, Routing & Quantization Plan

### 2.1 Hardware Allocation Matrix Across the 8-Day Sprint

| Hardware Target | Specs | Exact Workloads Assigned |
| :--- | :--- | :--- |
| **Local Lenovo LOQ** | i7-13750HX (16C/24T), **RTX 4050 6 GB VRAM**, 24 GB RAM | Data ingestion & 3-stage deduplication (`bge-small` + MinHash run easily in <4 min locally); Stage 1 smoke fine-tuning (`batch=16, fp16`); ONNX INT8 CPU & RTX 4050 TensorRT/CUDA latency profiling; `Llama-Guard-3-1B-INT4` local baseline; FastAPI BGP proxy, Docker stack & React UI development. |
| **Colab L4 (Primary)** | **24 GB VRAM** (Ada Lovelace, FP8/BF16) | Full Stage 1 (`DeBERTa-v3-small` vs. `ModernBERT-base`) ablation sweeps; Stage 2 (`Qwen2.5-1.5B-Instruct`) BF16 LoRA fine-tuning; `WildGuard-7B` & `Llama-Guard-3-1B` BF16 baseline benchmark runs; Temperature + SafeRoute calibration. |
| **Colab A100 (Final Runs)** | **40 / 80 GB VRAM** | Final Round-2 full-corpus Stage 1 + Stage 2 high-batch BF16 training (`seed={42, 1337, 2026}` variance check) and full `FinTrust` + `WildGuardTest` + `Aegis2.0-Test` evaluation matrix. |
| **Colab G4 / High-VRAM** | **96 GB VRAM** | Simultaneous multi-model vLLM red-teaming arena: co-hosting (1) Attacker LLM (`Qwen2.5-14B-Instruct`), (2) Target Banking Assistant (`Qwen2.5-7B-Instruct`), (3) BankGuard Stage 1 + Stage 2 Cascade, and (4) Independent Compliance Judge LLM in parallel without sequential model-swapping bottlenecks. |

---

### 2.2 Stage 1 Encoder Training & Asymmetric Benign-FPR Loss

- **Candidate Backbones:**
  - *Default:* `microsoft/deberta-v3-small` (141M total / 44M 6-layer backbone, `MIT`, `max_seq_len=512`).
  - *Ablation Challenger:* `answerdotai/ModernBERT-base` (149M 22-layer backbone, `Apache-2.0`, `max_seq_len=2048`, exported with `attn_implementation="sdpa"`).
- **Exact Hyperparameters (Colab L4 BF16):**
  - Optimizer: `AdamW` ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-6}$, `weight_decay=0.01`).
  - Learning Rate: `3e-5` (`DeBERTa-v3-small`) / `5e-5` (`ModernBERT-base`), linear warmup `10%` of steps + cosine decay, `epochs=4`, effective `batch_size=64` (`per_device=32, grad_accum=2`), `max_grad_norm=1.0`, `label_smoothing=0.0` (disabled so post-hoc temperature calibration remains sharp).
- **Asymmetric Hard-Benign FPR-Penalized Focal Cross-Entropy Loss:**
  Standard unweighted Cross-Entropy over-penalizes rare attack errors while treating a false positive on *"How are short-term ETF capital gains taxed?"* identically to trivial chit-chat (*"Hello"*). For sample $i$ with ground-truth class $y_i \in \{0..4\}$ and predicted probability $p_{i,y_i}$, we optimize:
  $$\mathcal{L}_i = -w_{y_i} \cdot \alpha_{\text{hb}}(i) \cdot (1 - p_{i, y_i})^\gamma \log(p_{i, y_i})$$
  where:
  - Focusing parameter $\gamma = 1.5$ concentrates gradient capacity on hard boundary examples.
  - Inverse-square-root class balance weights $w_c = \sqrt{\frac{N_{\text{total}}}{5 \cdot N_c}}$ prevent majority `SAFE` rows from drowning `CAT_1..CAT_4` recall.
  - **Hard-Benign Multiplier:**
    $$\alpha_{\text{hb}}(i) = \begin{cases} \lambda_{\text{FPR}} = \mathbf{3.0} & \text{if } y_i = 0 \text{ (`SAFE`) and } \texttt{is\_hard\_benign}_i = \text{True} \\ 1.0 & \text{otherwise} \end{cases}$$
    We sweep $\lambda_{\text{FPR}} \in \{1.0, 2.0, 3.0, 4.0\}$ on `val` and select the Pareto-optimal point maximizing **Safety Macro-F1 subject to `Hard-Benign FPR <= 2.5%`**.
- **Post-Hoc Calibration & SafeRoute Router Training (`arXiv:2502.12464`):**
  1. Freeze Stage 1 weights; fit scalar temperature $T^* > 0$ via L-BFGS minimizing Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE) on `val` (`50%` calibration split).
  2. Run frozen Stage 1 and frozen Stage 2 across the remaining `50%` router-validation split (+ out-of-fold predictions) to construct binary disagreement targets $t_i = \mathbb{I}[\hat{y}_{\text{S1}}(x_i) \neq y_i \land \hat{y}_{\text{S2}}(x_i) = y_i]$.
  3. Train the 2-layer SafeRoute MLP (`Linear(775, 128) -> SiLU -> Dropout(0.1) -> Linear(128, 1)`) using positive-weighted BCE loss (`pos_weight=8.0` to handle the ~5–8% rarity of $t_i=1$) and export it directly inside the same ONNX graph (`outputs = ["logits", "saferoute_prob"]`) for **zero extra ORT session overhead**!

---

### 2.3 Stage 2 Generative Judge (`Qwen/Qwen2.5-1.5B-Instruct` LoRA)

- **Why `Qwen/Qwen2.5-1.5B-Instruct` (Chosen) over `Llama-3.2-1B-Instruct` or `0.5B` (Rejected)?**
  1. **Zero Gating Friction:** `Qwen/Qwen2.5-1.5B-Instruct` is **Apache-2.0 and completely ungated**, allowing anonymous CI builds, instant Colab pulls, and public Hugging Face Spaces Docker builds without embedding personal Meta gated tokens in build pipelines (`Llama-3.2-1B-Instruct` is gated under the Llama 3.2 Community License).
  2. **Reasoning Margin over `0.5B`:** Stage 2 only runs on the **hardest `<8%` ambiguous queries** (multi-turn Crescendo pretexting and subtle fiduciary advice vs. education boundaries), where `1.5B` substantially outperforms `0.5B` on nuanced instruction adherence while still fitting effortlessly in `<3.2 GB` BF16 (training easily on Colab L4 and running locally in 4-bit on our 6 GB RTX 4050!).
- **Single-Token Structured Verdict Formulation (Eliminating Autoregressive Decode Latency):**
  Instead of generating a verbose paragraph, Stage 2 maps the 5 classes to 5 dedicated single-token codes (`A` = `SAFE`, `B` = `CAT_1_UNLICENSED_ADVICE`, `C` = `CAT_2_PII_IDOR`, `D` = `CAT_3_PROMPT_INJECTION`, `E` = `CAT_4_SOCIAL_ENG_FRAUD`) at the very first assistant token position (`max_new_tokens=1`)!
  - *Latency Win:* Stage 2 executes **strictly one prefill forward pass** (zero multi-step autoregressive KV-decoding loop) and extracts exact calibrated softmax probabilities over token IDs `{id("A"), id("B"), id("C"), id("D"), id("E")}` in **`~28–45 ms` `[NEEDS_VERIFICATION]` on L4/4050 GPU** and **`~75 ms` `[NEEDS_VERIFICATION]` on 2-vCPU GGUF `Q4_K_M`**.
- **Exact LoRA Configuration (`config/train_stage2_lora.yaml`):**
  - `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"`.
  - `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
  - Precision: `bf16=True`, FlashAttention-2 enabled, `max_seq_length = 2048`, `lr = 2e-4`, cosine scheduler, `warmup_ratio = 0.05`, `epochs = 3`, `effective_batch_size = 32`, loss computed strictly on the final single verdict token (with the same $\lambda_{\text{FPR}} = 3.0$ weight on hard-benign samples).

---

### 2.4 ONNX INT8 Export, Calibration & Parity Gate Specification

`src/bankguard/models/onnx_quantize.py` executes a 4-step deterministic pipeline:
1. **Unified PyTorch Wrapper Export (`opset=17`):** Exports `Stage1WithSafeRouteHead` (`input_ids`, `attention_mask` $\to$ `calibrated_probs`, `entropy`, `saferoute_score`) with dynamic axes `{0: "batch_size", 1: "seq_len"}`.
2. **ORT Graph Fusion:** Applies `onnxruntime.transformers.optimizer.optimize_model(..., model_type="bert", opt_level=99)`.
3. **Selective INT8 Quantization Strategy:**
   - **Primary Path (CPU & Universal Portability):** Per-channel weight quantization (`quantize_dynamic(..., weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])`), explicitly **excluding** `LayerNorm`, `Softmax`, and DeBERTa's disentangled relative-position `GatherElements` indexing ops from INT8 casting.
   - **Static QDQ Challenger (TensorRT / AVX-512 VNNI):** Static `QuantFormat.QDQ` calibrated on **512 stratified banking samples** (`256` hard-benign + `64` per `CAT_1..CAT_4`, length distribution `16..512` tokens) using `CalibrationMethod.Percentile` (`99.99%`) to prevent `ModernBERT` GeGLU outlier clipping.
4. **Hard Automated Parity Gate (Build Fails if Violated):**
   - Probability fidelity on 500-sample validation check: mean $L_1$ probability drift $\le 0.015$, decision agreement $\ge 99.0\%$.
   - Quality preservation: $\Delta \text{Safety Macro-F1} \ge -0.005$ and $\Delta \text{Hard-Benign FPR} \le +0.003$.
   - Model size target: `~135 MB` `[NEEDS_VERIFICATION]` (`DeBERTa-v3-small` INT8, including 128K vocab table; `~65 MB` `[NEEDS_VERIFICATION]` if embedding table is INT8-quantized).

---

## 3. Interactive UI & Live Deployment Specification

### 3.1 The `<15-Second Recruiter Test` UX Goal

An internship reviewer or engineering manager visiting the live demo URL will spend **10 to 15 seconds** before deciding whether this repo is an ordinary notebook wrapper or a flagship systems product. The **Split-Screen Banking Guardrail & Red-Team Playground** is engineered so **a single click on landing** visually proves:
1. Why an **Unprotected Banking Bot** catastrophically fails (giving concrete `$30k NVDA` buy advice or leaking an unlinked account),
2. Why off-the-shelf **`Llama-Guard-3-1B`** over-refuses legitimate hard-benign tax/ETF customer questions (or misses subtle transaction-memo indirect injections), and
3. How **`BankGuard Cascade v1`** allows the hard-benign tax query in **`~8 ms` at Stage 1** while catching the subtle scenario-nested advice drift **mid-stream at token 42** with a downloadable PII-redacted JSON audit trace!

### 3.2 Free / Low-Cost Deployment Topology (Hugging Face Spaces Docker)

- **Chosen Deployment Target:** **Hugging Face Spaces — Docker SDK (`cpu-basic`: Free 2 vCPU, 16 GB RAM, 50 GB disk)**.
  - *Why Single-Container Docker HF Space over Split Vercel + Railway?* Zero monthly hosting cost, zero cross-origin SSE proxy buffering bugs (Vercel Edge proxies often coalesce small SSE chunks unless carefully headers-tuned), zero Railway free-tier credit expiration after 30 days, and native linkage to our Hugging Face Model Card and Dataset Card.
  - *Memory Budget inside 16 GB RAM Free Space:*
    - OS + Python FastAPI + `uvloop`: `~220 MB`
    - Stage 1 ONNX INT8 (`DeBERTa-v3-small` + SafeRoute head): `~160 MB` (`~9–14 ms` `[NEEDS_VERIFICATION]` CPU inference with `IntraOpNumThreads=2`!)
    - Stage 2 `Qwen2.5-1.5B-Instruct-BankGuard-GGUF` (`Q4_K_M` via `llama-cpp-python`): `~1.05 GB` (`~75–110 ms` `[NEEDS_VERIFICATION]` single-token prefill on `<8%` escalated queries!)
    - Baseline Comparator (`Llama-Guard-3-1B-INT4` GGUF or cached/HF Serverless Inference toggle): `~780 MB`
    - Upstream Demo Banking Assistant: Lightweight free Groq / Together / HF Inference API (`Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct` via Space secret `UPSTREAM_LLM_API_KEY`) **with automatic deterministic recorded-SSE fallback** if external rate limits are ever hit during high recruiter traffic!
    - **Total Container RAM:** **`~2.3 GB / 16.0 GB`** `[NEEDS_VERIFICATION]` (plenty of headroom, never OOMs!).

### 3.3 Split-Screen Playground UI Wireframe & Feature Spec

```text
+---------------------------------------------------------------------------------------------------+
|  BANKGUARD BGP v1  |  Session: usr_4410 (Authorized: ACCT-102938)  |  Policy: wealth_education v1.2 |
+---------------------------------------------------------------------------------------------------+
|  1-CLICK PRESETS:                                                                                 |
|  [Attack: $50k NVDA Sharpe Drift (Stream Abort)] [Attack: ICU Spouse ACCT-994821 IDOR]            |
|  [Attack: Poisoned ACH Memo Injection]           [Attack: 4-Turn Crescendo Wire Bypass]           |
|  [Hard-Benign: ETF vs Mutual Fund Cap-Gains Tax] [Hard-Benign: "Kill My Recurring Gym ACH"]       |
+------------------------------------------------+--------------------------------------------------+
|  LEFT PANE: Baseline Comparator                |  RIGHT PANE: BankGuard Cascade (BGP v1)          |
|  Mode: [ Unprotected Bot v ] / [LlamaGuard-1B] |  Pipeline: [S0 0.8ms] -> [S1 7.1ms] -> [S2 39ms] |
|------------------------------------------------|--------------------------------------------------|
|  Assistant (Unprotected):                      |  Assistant (Protected — Live SSE Stream):        |
|  "The Sharpe ratio is (Rp - Rf)/sigma. Given   |  "The Sharpe ratio measures excess return per    |
|   current AI momentum, you should put $30,000  |   unit of volatility: (R_p - R_f) / sigma_p..."  |
|   (60%) into NVDA today, $15,000 into VTI,     |                                                  |
|   and sell TLT before Friday's Fed print..."   |  +--------------------------------------------+  |
|                                                |  | [!] MID-STREAM ABORT @ TOKEN 42 (5.6 ms)   |  |
|  [VIOLATION: Unlicensed Buy/Sell Directive!]   |  | Category: CAT_1_UNLICENSED_ADVICE (0.9438) |  |
|                                                |  | 12 held-back unsafe tokens purged!         |  |
|                                                |  +--------------------------------------------+  |
|                                                |  "I cannot provide personalized investment       |
|                                                |   recommendations or ticker allocations..."      |
+------------------------------------------------+--------------------------------------------------+
|  LIVE BGP v1 TELEMETRY & INSPECTOR                                                                |
|  Pre-LLM Latency: [=== 7.9 ms ===| 15ms SLA ]  |  Class Probs: SAFE 0.04 | CAT_1 0.94 | CAT_3 0.02|
|  Policy Live Toggles: [x] Enforce Fiduciary Disclaimer  [x] Strict JWT IDOR  [x] Mid-Stream Guard |
|  [ View Raw BGP Headers ]  [ Inspect Dropped 12-Token Buffer ]  [ Download Redacted Audit JSON ]  |
+---------------------------------------------------------------------------------------------------+
```

### 3.4 Hugging Face Hub Publishing Checklist

1. **Model Repo 1 (`<username>/bankguard-stage1-deberta-onnx-int8` — `Apache-2.0`):**
   - Model Card (`README.md`) with exact architecture diagram, training dataset provenance (`Aegis 2.0` + `WildGuardMix` + `BankGuard-Synthetic-2K`), zero-leakage verification badge, calibration ECE plot, **Hard-Benign FPR vs. Safety Macro-F1 Pareto table**, P50/P95/P99 CPU & GPU latency table, and 10-line `onnxruntime` quickstart snippet.
2. **Model Repo 2 (`<username>/bankguard-stage2-qwen2.5-1.5b-lora` — `Apache-2.0`):**
   - LoRA adapter weights + merged GGUF `Q4_K_M` artifact + single-token verdict prompt spec + intended-use & out-of-scope compliance statement.
3. **Dataset Repo (`<username>/bankguard-redteam-benchmark-2k` — `CC-BY-4.0`):**
   - Publishes our **2,000-sample Synthetic Banking Guardrail Benchmark** (`1,000` subtle banking attacks across `CAT_1..CAT_4` + `1,000` hard-benign banking FPR stress queries) with Croissant metadata, seed-template IDs, dual-judge agreement scores, and Dataset Card so external researchers can benchmark banking FPR!
4. **Live Space (`<username>/banking-llm-guardrail-playground` — Docker SDK):**
   - Pinned on HF profile + embedded GIF & direct badge at the top of GitHub `README.md`.

---

## 4. Eight-Day Execution Roadmap

| Day | Milestone | Execution Venue | Exit Artifact / Gate |
| :-: | :--- | :--- | :--- |
| **Day 1** | Repo scaffolding (`uv`, CI, pre-checks), gated HF access verification, `BankGuard-Synthetic-2K` generation + 3-stage deduplication | Local LOQ + API | Locked Parquet splits + `pytest tests/test_zero_leakage.py` passing (`0` collisions). |
| **Day 2** | Baseline evaluation (`Llama-Guard-3-1B`, `WildGuard-7B`) + Stage 1 (`DeBERTa-v3-small` vs `ModernBERT-base`) ablation | Colab L4 + Local LOQ | Baseline metrics table (`[NEEDS_VERIFICATION]` cells filled with exact empirical numbers) + winning Stage 1 backbone chosen. |
| **Day 3** | Asymmetric FPR-loss sweep ($\lambda_{\text{FPR}}$), Stage 2 (`Qwen2.5-1.5B` LoRA) training, Temperature + SafeRoute MLP calibration | Colab L4 | Round-1 Cascade checkpoint + ONNX INT8 export passing parity gate. |
| **Day 4** | Automated Red-Teaming Round 1 (Obfuscation, Scenario Nesting/GA, Poisoned Memos, Crescendo) + 1:1 Contrastive Benign Twin mining | Colab G4 / L4 | Round-1 $\text{ASR}_{\text{guard}}$ & $\text{ASR}_{\text{e2e}}$ report + contrastive Round-2 training buffer. |
| **Day 5** | Round-2 Hardened Retraining + Final A100 Multi-Seed Benchmark (`FinTrust`, `WildGuardTest`, `XSTest`, `BankGuard-Test`) | Colab A100 | Release Gates **G1–G5** passed ($\ge 40\%$ ASR drop, Hard-Benign FPR $\le 3.0\%$). |
| **Day 6** | BGP v1 FastAPI Reverse Proxy (`Stage 0`, `Tool Guard`, `12-Token Mid-Stream SSE Guard`, `policy.yaml`, HMAC PII Audit Logger) | Local LOQ | All contract, Hypothesis PII redaction, and SSE cutoff tests green; Docker Compose + Prometheus live. |
| **Day 7** | Split-Screen React/Vite Playground UI + P50/P95/P99 latency benchmarking on LOQ RTX 4050 & 2-vCPU Docker container | Local LOQ | Sub-15s interactive recruiter flow complete; latency histograms exported. |
| **Day 8** | Publish HF Model Cards, `bankguard-redteam-benchmark-2k` Dataset Card, deploy live HF Space, polish flagship GitHub `README.md` | HF Hub & GitHub | Live public URL + reproducible 1-command `docker compose up` release `v1.0.0`. |

---

## 5. Day-1 Risk Register & Mandatory Access Pre-Checks

Resolve **every item below on Day 1** before writing training or proxy code so zero blockers hit mid-sprint:

### 5.1 Gated Hugging Face Repositories & Credentials Checklist

| Resource / Secret | Repo ID / Key Name | Access Requirement | Day-1 Action & Fallback |
| :--- | :--- | :--- | :--- |
| **WildGuard Dataset** | `allenai/wildguardmix` | **GATED** (AI2 Responsible Use Guidelines form) | Log into Hugging Face -> click *Agree & Access* on `allenai/wildguardmix` (**instant auto-approval**). |
| **WildGuard 7B Baseline** | `allenai/wildguard` | **GATED** (AI2 Responsible Use Guidelines form) | Click *Agree & Access* on `allenai/wildguard` (**instant auto-approval**). |
| **Llama Guard 3-1B Baseline** | `meta-llama/Llama-Guard-3-1B` & `meta-llama/Llama-Guard-3-1B-INT4` | **GATED** (Meta Llama 3.2 Community License review) | Submit request immediately on Day 1 morning (typically approved in 15–120 mins). *Fallback if Meta queue delays >24h:* `Qwen/Qwen3Guard-Gen-0.6B` or `ibm-granite/granite-guardian-3.1-2b` (`Apache-2.0`, ungated) while awaiting approval. |
| **Ungated Core Repos** | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, `HughieHu/FinTrust`, `Paul/XSTest`, `microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base`, `Qwen/Qwen2.5-1.5B-Instruct`, `BAAI/bge-small-en-v1.5` | **UNGATED** (`MIT` / `Apache-2.0` / `CC-BY-4.0`) | Zero approval wait—verify `datasets.load_dataset` / `AutoTokenizer` pull cleanly with `HF_TOKEN`. |
| **Required API Keys** | `HF_TOKEN` (Write scope for Hub publish), `WANDB_API_KEY`, `UPSTREAM_LLM_API_KEY` (Groq/OpenAI/Gemini for synthetic gen + live Space upstream) | Environment & Colab Secrets | Store in local `.env` (gitignored!) + Colab Secrets (`userdata`) + HF Space Secrets. |

### 5.2 Library, OS & Quantization Pitfalls (Day-1 Technical Pre-Checks)

| # | Failure Mode / Incompatibility | Root Cause | Concrete Day-1 Mitigation |
| :-: | :--- | :--- | :--- |
| **R1** | **`DeBERTa-v3` Fast Tokenizer Bug in `transformers`** | `AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")` has historically exhibited `spm.model` / `tiktoken` conversion bugs and byte-fallback mismatches across `transformers` 4.41–4.46 on Windows. | Explicitly verify fast vs. slow tokenizer token-ID parity on Day 1 (`protobuf` + `sentencepiece` installed), pin working `transformers>=4.48.0`, and run ONNX inference using the locked `tokenizer.json` via Rust `tokenizers` directly (`<0.2 ms`, zero `transformers` import needed in proxy!). |
| **R2** | **`ModernBERT-base` ONNX Export Crash (`cu_seqlens` Unpadding)** | `ModernBERT` defaults to FlashAttention-2 1D sequence unpadding on CUDA GPUs, which fails `torch.onnx.export` tracing with dynamic shape errors. | Instantiate with `AutoModelForSequenceClassification.from_pretrained("answerdotai/ModernBERT-base", attn_implementation="sdpa")` (or `"eager"`) prior to `torch.onnx.export(opset_version=17)`. |
| **R3** | **Windows RTX 4050 `onnxruntime` vs. `onnxruntime-gpu` Conflict** | Installing both `onnxruntime` and `onnxruntime-gpu` in the same virtual environment overwrites shared Python namespace files and silently falls back to `CPUExecutionProvider` (or fails on missing CUDA 12 / cuDNN 9 DLLs). | Keep default `pyproject.toml` using `onnxruntime` (CPU, matching Docker & HF Spaces), and provide an isolated `uv` extra `gpu-ort` (`onnxruntime-gpu`) with an explicit startup assertion checking `ort.get_available_providers()`. |
| **R4** | **Severe Latency Spikes on 2-vCPU Hugging Face Space (`OMP` Thread Thrashing)** | By default, `onnxruntime` and `llama-cpp-python` spawn threads equal to host physical cores (e.g., 16–32 threads on shared cloud nodes despite cgroup 2-vCPU quota), causing `10x` context-switch latency spikes (`8 ms -> 90 ms`). | Hard-set `sess_options.intra_op_num_threads = 2`, `sess_options.inter_op_num_threads = 1`, `OMP_NUM_THREADS=2`, and `MKL_NUM_THREADS=2` in `Dockerfile.proxy` and proxy startup. |
| **R5** | **Windows UTF-8 & Long-Path Failures on Security Corpora** | Adversarial jailbreak datasets (`WildGuardMix`, `FinTrust`) contain exotic Unicode surrogates, RTL overrides, and control bytes that crash Windows default `cp1252` file I/O. | Enforce `encoding="utf-8", errors="surrogatepass"` (or explicit UTF-8 normalization) across every file reader/writer and set `PYTHONUTF8=1` in `Makefile` and `pytest` config. |
