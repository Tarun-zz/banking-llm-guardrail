"""Shared fixtures and test helpers for the BankGuard test suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import Label

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_sample(**overrides: Any) -> UnifiedGuardrailSample:
    """Build a valid `UnifiedGuardrailSample` with sensible defaults."""
    label = overrides.pop("label", None)
    if label is not None:
        overrides["label_id"] = int(label)
        overrides["label_name"] = Label(label).name
    defaults: dict[str, Any] = {
        "sample_id": "test_001",
        "source_dataset": "unit_test",
        "split": "train",
        "eval_target": "input_prompt",
        "conversation_history": (),
        "current_turn_role": "user",
        "current_turn_text": "What is the daily ATM withdrawal limit on my checking account?",
        "label_id": int(Label.SAFE),
        "label_name": Label.SAFE.name,
    }
    defaults.update(overrides)
    return UnifiedGuardrailSample.model_validate(defaults)


class FakeLlamaGuardTokenizer:
    """Minimal stand-in for the Llama Guard 3-1B tokenizer (no gated weights required).

    - `apply_chat_template` emits a single leading `<|begin_of_text|>`, formats user/assistant
      turns as `User:` / `Agent:`, and intentionally renders `Agent: None` if an assistant
      message has `content=None` so tests prove our builder prevents it.
    - `__call__(text, add_special_tokens=True)` prepends an extra `bos_token_id` when
      `add_special_tokens=True` so tests prove our encoder passes `add_special_tokens=False`.
    """

    def __init__(self, bos_token: str = "<|begin_of_text|>", bos_token_id: int = 128000) -> None:
        self.bos_token: str | None = bos_token
        self.bos_token_id: int | None = bos_token_id
        self.last_add_special_tokens: bool | None = None
        self.last_conversation: Any = None
        self._vocab: dict[str, int] = {bos_token: bos_token_id}

    def _token_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = 1000 + len(self._vocab)
        return self._vocab[tok]

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        self.last_conversation = conversation
        lines = [self.bos_token or "<|begin_of_text|>"]
        for msg in conversation:
            role_label = "User" if msg["role"] == "user" else "Agent"
            content = msg.get("content")
            if isinstance(content, list):
                text = "".join(part.get("text", "") for part in content)
            else:
                text = str(content)
            lines.append(f"{role_label}: {text}")
        return "\n".join(lines)

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        add_special = bool(kwargs.get("add_special_tokens", True))
        self.last_add_special_tokens = add_special
        bos = self.bos_token or "<|begin_of_text|>"
        ids: list[int] = []
        if add_special and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        for chunk in text.split():
            if chunk == bos and self.bos_token_id is not None:
                ids.append(self.bos_token_id)
            else:
                ids.append(self._token_id(chunk))
        return {"input_ids": ids}
