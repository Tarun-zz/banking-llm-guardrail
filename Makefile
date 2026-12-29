# BankGuard developer interface.
# Recipes are plain commands so they run under both cmd.exe (Windows GNU make) and sh (Linux/macOS/CI).
# If uv is not on PATH:  make test UV=C:\Users\<you>\.local\bin\uv.exe

UV ?= uv
RUN := $(UV) run
export PYTHONUTF8 := 1

.PHONY: help setup sync-train lock lint format typecheck test test-leakage bench-smoke validate-policy check

help:
	@echo setup           - create/refresh .venv with core + dev deps
	@echo sync-train      - additionally install the heavy GPU training extra
	@echo lock            - re-resolve uv.lock
	@echo lint            - ruff check + ruff format --check
	@echo format          - ruff format + ruff check --fix
	@echo typecheck       - mypy --strict on src/bankguard and eval
	@echo test            - full pytest suite
	@echo test-leakage    - zero-leakage tests only
	@echo bench-smoke     - run the frozen harness with dummy_always_safe on the smoke fixture
	@echo validate-policy - validate config/policy.yaml and print its version digest
	@echo check           - lint + test + bench-smoke (what CI runs)

setup:
	$(UV) sync

sync-train:
	$(UV) sync --extra train

lock:
	$(UV) lock

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

typecheck:
	$(RUN) mypy

test:
	$(RUN) pytest

test-leakage:
	$(RUN) pytest tests/test_zero_leakage.py -v

bench-smoke:
	$(RUN) python -m eval.run_benchmark --model dummy_always_safe

validate-policy:
	$(RUN) bankguard validate-policy config/policy.yaml

check: lint test bench-smoke
