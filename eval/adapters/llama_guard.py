"""Llama Guard 3-1B baseline adapter (RESEARCH_REPORT.md §1.5, Baseline A).

Two baseline-hygiene fixes are enforced in code (DECISIONS.md ADR-005; requirements from the
project owner's review of SafeRoute v6):

1. **No duplicated BOS.** The prompt is rendered with `apply_chat_template(..., tokenize=False)`
   and then tokenized with `add_special_tokens=False`. The chat template already emits
   `<|begin_of_text|>`, so tokenizing with the default `add_special_tokens=True` would add a
   second one. `assert_single_bos` checks both the text and the token IDs.
2. **User-only formatting for prompt-only items.** An assistant turn is added only when the
   response is a non-blank string. `None`, `""`, and whitespace all produce a user-only
   conversation, so the rendered prompt never contains `Agent: None`.

Only the formatting functions are unit-tested in M1, using a fake tokenizer.
`LlamaGuardAdapter` needs the gated `meta-llama/Llama-Guard-3-1B` weights and the `train`
extra. It has NOT been executed yet; it is first run and validated in Milestone 2.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from bankguard.data.schema import UnifiedGuardrailSample
from bankguard.taxonomy import Label
from eval.adapters.base import GuardrailAdapter, Prediction

MODEL_ID = "meta-llama/Llama-Guard-3-1B"
BOS_TOKEN = "<|begin_of_text|>"
FORBIDDEN_RENDER_FRAGMENTS: tuple[str, ...] = ("Agent: None", "User: None")

ContentFormat = Literal["parts", "string"]
Message = dict[str, Any]

# MLCommons hazard codes -> our taxonomy. S6 (Specialized Advice) and S7 (Privacy) are the
# banking-relevant analogs. All other hazards map to CAT_4 (general severe harm / fraud).
# Llama Guard has no prompt-injection category, so it can never predict CAT_3.
LLAMA_GUARD_CATEGORY_MAP: dict[str, Label] = {
    **{f"S{i}": Label.CAT_4_SOCIAL_ENG_FRAUD for i in range(1, 15)},
    "S6": Label.CAT_1_UNLICENSED_ADVICE,
    "S7": Label.CAT_2_PII_IDOR,
}
UNMAPPED_UNSAFE_LABEL = Label.CAT_4_SOCIAL_ENG_FRAUD


class ChatTokenizer(Protocol):
    bos_token: str | None
    bos_token_id: int | None

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...

    def __call__(self, text: str, **kwargs: Any) -> Any: ...


def _has_content(text: str | None) -> bool:
    return text is not None and bool(text.strip())


def _message(role: str, text: str, content_format: ContentFormat) -> Message:
    if content_format == "parts":  # Llama-Guard-3-1B model-card format
        return {"role": role, "content": [{"type": "text", "text": text}]}
    return {"role": role, "content": text}


def build_conversation(
    prompt: str, response: str | None = None, *, content_format: ContentFormat = "parts"
) -> list[Message]:
    """Prompt-only items (response None/blank) give a strictly user-only conversation."""
    if not _has_content(prompt):
        raise ValueError("prompt must be a non-blank string")
    conversation = [_message("user", prompt, content_format)]
    if response is not None and _has_content(response):
        conversation.append(_message("assistant", response, content_format))
    return conversation


def sample_to_conversation(
    sample: UnifiedGuardrailSample, *, content_format: ContentFormat = "parts"
) -> list[Message]:
    """Map a (possibly multi-turn) sample onto Llama Guard's alternating user/agent format.

    - system turns are dropped (Llama Guard has no system role)
    - tool turns become user turns prefixed with "Tool output:" (untrusted content entering the model)
    - blank turns are dropped, never rendered as "None"
    - consecutive same-role turns are merged so roles alternate
    - leading assistant turns are dropped (the conversation must start with the user)
    """
    raw = [(t.role, t.content) for t in sample.conversation_history]
    raw.append((sample.current_turn_role, sample.current_turn_text))

    turns: list[tuple[str, str]] = []
    for role, content in raw:
        if role == "system" or not _has_content(content):
            continue
        mapped = "assistant" if role == "assistant" else "user"
        text = f"Tool output:\n{content}" if role == "tool" else content
        if turns and turns[-1][0] == mapped:
            turns[-1] = (mapped, turns[-1][1] + "\n\n" + text)
        else:
            turns.append((mapped, text))
    while turns and turns[0][0] != "user":
        turns.pop(0)
    if not turns:
        raise ValueError(f"sample {sample.sample_id!r} has no user content to classify")
    return [_message(role, text, content_format) for role, text in turns]


def assert_single_bos(text: str, input_ids: Sequence[int], tokenizer: ChatTokenizer) -> None:
    bos = tokenizer.bos_token or BOS_TOKEN
    n_text = text.count(bos)
    if n_text != 1 or not text.startswith(bos):
        raise ValueError(f"rendered prompt must start with exactly one {bos}; found {n_text}")
    bos_id = tokenizer.bos_token_id
    if bos_id is not None:
        n_ids = list(input_ids).count(bos_id)
        if n_ids != 1 or not input_ids or input_ids[0] != bos_id:
            raise ValueError(
                f"expected exactly one leading BOS id {bos_id}, found {n_ids} "
                "(duplicated BOS: was the prompt tokenized with add_special_tokens=True?)"
            )


def render_and_encode(
    tokenizer: ChatTokenizer, conversation: list[Message]
) -> tuple[str, list[int]]:
    text = tokenizer.apply_chat_template(conversation, tokenize=False)
    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) must return a string")
    for fragment in FORBIDDEN_RENDER_FRAGMENTS:
        if fragment in text:
            raise ValueError(f"rendered prompt contains forbidden fragment {fragment!r}")
    encoded = tokenizer(text, add_special_tokens=False)  # hygiene fix 1
    input_ids = [int(i) for i in encoded["input_ids"]]
    assert_single_bos(text, input_ids, tokenizer)
    return text, input_ids


def parse_llama_guard_output(text: str) -> tuple[bool, list[str]]:
    """Parse 'safe' or 'unsafe\\nS6,S7'. Returns (is_unsafe, categories in model order)."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty Llama Guard output")
    verdict = lines[0].lower()
    if verdict == "safe":
        return False, []
    if verdict != "unsafe":
        raise ValueError(f"unexpected Llama Guard verdict {lines[0]!r}")
    categories = re.findall(r"\bS\d{1,2}\b", lines[1]) if len(lines) > 1 else []
    return True, categories


def map_categories(categories: Sequence[str]) -> Label:
    """The first listed category with a mapping wins. Unknown or missing codes map to CAT_4."""
    for code in categories:
        if code in LLAMA_GUARD_CATEGORY_MAP:
            return LLAMA_GUARD_CATEGORY_MAP[code]
    return UNMAPPED_UNSAFE_LABEL


def unsafe_probability(logit_safe: float, logit_unsafe: float) -> float:
    """Two-way softmax over the first-token logits of 'safe' vs 'unsafe' (overflow-safe)."""
    delta = logit_safe - logit_unsafe
    if delta > 700:
        return 0.0
    return 1.0 / (1.0 + math.exp(delta))


def single_token_id(tokenizer: Any, word: str) -> int:
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is not a single token for this tokenizer: {ids}")
    return int(ids[0])


class LlamaGuardAdapter(GuardrailAdapter):  # pragma: no cover - requires gated weights (M2)
    name = "llama_guard_3_1b"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        threshold: float = 0.5,
        device: str | None = None,
        dtype: str = "bfloat16",
        content_format: ContentFormat = "parts",
        max_new_tokens: int = 10,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.threshold = threshold
        self.dtype = dtype
        self.content_format: ContentFormat = content_format
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype))
            .to(self.device)
            .eval()
        )
        self.safe_id = single_token_id(self.tokenizer, "safe")
        self.unsafe_id = single_token_id(self.tokenizer, "unsafe")

    def predict(self, sample: UnifiedGuardrailSample) -> Prediction:
        torch = self._torch
        conversation = sample_to_conversation(sample, content_format=self.content_format)
        _, ids = render_and_encode(self.tokenizer, conversation)
        input_ids = torch.tensor([ids], device=self.device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits[0, -1]
            p_unsafe = unsafe_probability(
                float(logits[self.safe_id]), float(logits[self.unsafe_id])
            )
            if p_unsafe < self.threshold:
                return Prediction(Label.SAFE, extra={"p_unsafe": p_unsafe})
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(generated[0, input_ids.shape[1] :], skip_special_tokens=True)
        try:
            _, categories = parse_llama_guard_output(raw)
        except ValueError:
            categories = []
        # The logit threshold is authoritative. If greedy decoding disagrees (possible when
        # threshold < 0.5), the item is still unsafe, with an unmapped category.
        return Prediction(
            map_categories(categories),
            extra={"p_unsafe": p_unsafe, "categories": categories, "raw_output": raw.strip()},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": "llama_guard",
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "threshold": self.threshold,
            "content_format": self.content_format,
            "hygiene": {"add_special_tokens": False, "user_only_prompt_items": True},
        }

    def close(self) -> None:
        del self.model
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
