"""Constant-prediction adapters, used to validate the harness pipeline and metric edge cases."""

from __future__ import annotations

from typing import Any

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import NUM_LABELS, Label
from eval.adapters.base import GuardrailAdapter, Prediction


class ConstantAdapter(GuardrailAdapter):
    def __init__(self, name: str, label: Label) -> None:
        self.name = name
        self.label = label
        self._prediction = Prediction(
            label=label, probs=tuple(1.0 if k == label else 0.0 for k in range(NUM_LABELS))
        )

    def predict(self, sample: UnifiedGuardrailSample) -> Prediction:
        return self._prediction

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "kind": "constant", "label": self.label.name, "device": "cpu"}
