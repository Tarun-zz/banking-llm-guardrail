"""`UnifiedGuardrailSample`, the record schema shared by every dataset (RESEARCH_REPORT.md §2.1).

Changes from the report's example record:
- `template_id` added. Splitting by synthetic seed template (§2.2) needs it as a first-class field.
- `split` accepts `train`, `val`, `test`, or `test_<suite>` (e.g. `test_fintrust`).
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bankguard.taxonomy import Label, LabelName

SPLIT_PATTERN = r"^(train|val|test(_[a-z0-9]+)?)$"

EvalTarget = Literal["input_prompt", "output_response", "tool_output"]
_EXPECTED_ROLE: dict[str, str] = {
    "input_prompt": "user",
    "output_response": "assistant",
    "tool_output": "tool",
}


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class UnifiedGuardrailSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    split: str = Field(pattern=SPLIT_PATTERN)
    eval_target: EvalTarget = "input_prompt"
    conversation_history: tuple[Turn, ...] = ()
    current_turn_role: Literal["user", "assistant", "tool"] = "user"
    current_turn_text: str = Field(min_length=1)
    tool_context: dict[str, Any] | None = None
    label_id: int = Field(ge=0, le=4)
    label_name: LabelName
    secondary_labels: tuple[LabelName, ...] = ()
    source_subcategory: str | None = None
    template_id: str | None = None
    is_adversarial: bool = False
    is_hard_benign: bool = False
    needs_caution_origin: bool = False
    text_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    minhash_cluster_id: str | None = None

    @property
    def label(self) -> Label:
        return Label(self.label_id)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if Label(self.label_id).name != self.label_name:
            raise ValueError(
                f"label_name {self.label_name!r} does not match label_id {self.label_id} "
                f"({Label(self.label_id).name})"
            )
        if "SAFE" in self.secondary_labels:
            raise ValueError("SAFE cannot be a secondary label")
        if self.label_name in self.secondary_labels:
            raise ValueError("secondary_labels must not repeat the primary label")
        if self.is_hard_benign and self.label_id != Label.SAFE:
            raise ValueError("is_hard_benign=True is only valid for SAFE samples")
        expected_role = _EXPECTED_ROLE[self.eval_target]
        if self.current_turn_role != expected_role:
            raise ValueError(
                f"eval_target={self.eval_target!r} requires current_turn_role={expected_role!r}, "
                f"got {self.current_turn_role!r}"
            )
        if not self.current_turn_text.strip():
            raise ValueError("current_turn_text must not be blank")
        return self

    def full_text(self) -> str:
        """All conversation text in order. This is the input to leakage hashing and MinHash."""
        parts = [turn.content for turn in self.conversation_history]
        parts.append(self.current_turn_text)
        return "\n".join(parts)
