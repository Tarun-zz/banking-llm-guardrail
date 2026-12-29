"""Guardrail models (training milestones).

Planned modules, following DESIGN.md §1.2 and §2:
- `stage0_rules`  : NFKC canonicalizer, Luhn/SSN PII scanner, deterministic ABAC IDOR check
- `stage1_trainer`: DeBERTa-v3-small vs ModernBERT-base ablation, asymmetric Hard-Benign FPR focal loss
- `routing`       : temperature-scaled entropy router, learned SafeRoute router (arXiv:2502.12464),
                    and the hybrid OR, compared head to head (DECISIONS.md ADR-006)
- `stage2_lora`   : Qwen2.5-1.5B-Instruct LoRA single-token judge
- `onnx_quantize` : opset-17 export, selective INT8, parity gate
"""
