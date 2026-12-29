"""Adapter interface. Every guardrail the harness evaluates (dummies, baselines, our cascade) implements it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import NUM_LABELS, Label


@dataclass(frozen=True)
class Prediction:
    label: Label
    probs: tuple[float, ...] | None = None  # calibrated 5-class distribution, if the model has one
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.label, Label):
            raise TypeError(f"label must be a Label, got {type(self.label).__name__}")
        if self.probs is not None and len(self.probs) != NUM_LABELS:
            raise ValueError(f"probs must have {NUM_LABELS} entries, got {len(self.probs)}")


class GuardrailAdapter(ABC):
    name: str

    @abstractmethod
    def predict(self, sample: UnifiedGuardrailSample) -> Prediction: ...

    def describe(self) -> dict[str, Any]:
        """Device/runtime details recorded in the report (e.g. ORT providers, dtype)."""
        return {"name": self.name, "kind": type(self).__name__}

    def close(self) -> None:  # noqa: B027 - optional hook, intentionally a no-op by default
        """Release resources (GPU memory, sessions)."""
