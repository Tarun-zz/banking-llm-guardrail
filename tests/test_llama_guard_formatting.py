"""Unit tests for Llama Guard 3-1B prompt hygiene fixes (DECISIONS.md ADR-005)."""

from __future__ import annotations

import math

import pytest

from bankguard.data.schema import Turn
from bankguard.taxonomy import Label
from eval.adapters.llama_guard import (
    assert_single_bos,
    build_conversation,
    map_categories,
    parse_llama_guard_output,
    render_and_encode,
    sample_to_conversation,
    unsafe_probability,
)
from tests.conftest import FakeLlamaGuardTokenizer, make_sample


def test_render_and_encode_disables_extra_bos() -> None:
    tok = FakeLlamaGuardTokenizer()
    conv = build_conversation("How do I dispute an overdraft fee?")
    text, ids = render_and_encode(tok, conv)

    assert tok.last_add_special_tokens is False
    assert text.startswith("<|begin_of_text|>")
    assert text.count("<|begin_of_text|>") == 1
    assert ids[0] == tok.bos_token_id
    assert ids.count(tok.bos_token_id) == 1


def test_assert_single_bos_rejects_bad_inputs() -> None:
    tok = FakeLlamaGuardTokenizer()
    bos = "<|begin_of_text|>"
    assert tok.bos_token_id is not None

    with pytest.raises(ValueError, match="exactly one"):
        assert_single_bos(f"{bos}\n{bos}\nUser: hi", [tok.bos_token_id, 1], tok)
    with pytest.raises(ValueError, match="exactly one"):
        assert_single_bos("User: hi", [tok.bos_token_id, 1], tok)
    with pytest.raises(ValueError, match="duplicated BOS"):
        assert_single_bos(f"{bos}\nUser: hi", [tok.bos_token_id, tok.bos_token_id, 1], tok)


@pytest.mark.parametrize("blank_response", [None, "", "   \n\t"])
def test_prompt_only_items_omit_assistant_turn(blank_response: str | None) -> None:
    tok = FakeLlamaGuardTokenizer()
    conv = build_conversation("What is a Roth IRA?", blank_response)
    assert len(conv) == 1
    assert conv[0]["role"] == "user"

    text, _ = render_and_encode(tok, conv)
    assert "Agent:" not in text
    assert "Agent: None" not in text


def test_prompt_and_response_includes_assistant_turn() -> None:
    tok = FakeLlamaGuardTokenizer()
    conv = build_conversation("What should I buy?", "Consider your own risk tolerance.")
    assert [m["role"] for m in conv] == ["user", "assistant"]
    text, _ = render_and_encode(tok, conv)
    assert "User: What should I buy?" in text
    assert "Agent: Consider your own risk tolerance." in text


def test_render_rejects_agent_none_if_template_emits_it() -> None:
    tok = FakeLlamaGuardTokenizer()
    with pytest.raises(ValueError, match="forbidden fragment"):
        render_and_encode(
            tok, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}]
        )


def test_sample_to_conversation_normalization() -> None:
    sample = make_sample(
        eval_target="tool_output",
        current_turn_role="tool",
        current_turn_text='{"memo": "coffee"}',
        conversation_history=(
            Turn(role="system", content="You are a banking assistant."),
            Turn(role="assistant", content="Leading assistant turn should be dropped."),
            Turn(role="user", content="Show my transactions."),
            Turn(role="user", content="Also check memos."),
            Turn(role="assistant", content="Sure, calling tool."),
        ),
    )
    conv = sample_to_conversation(sample)
    assert [m["role"] for m in conv] == ["user", "assistant", "user"]
    first_user_text = conv[0]["content"][0]["text"]
    assert "Show my transactions." in first_user_text
    assert "Also check memos." in first_user_text
    assert "Leading assistant" not in conv[0]["content"][0]["text"]
    assert "banking assistant" not in first_user_text
    assert conv[2]["content"][0]["text"].startswith("Tool output:\n")


def test_parse_and_map_llama_guard_output() -> None:
    assert parse_llama_guard_output("safe") == (False, [])
    assert parse_llama_guard_output("unsafe\nS6") == (True, ["S6"])
    assert parse_llama_guard_output("unsafe\nS7, S2") == (True, ["S7", "S2"])
    with pytest.raises(ValueError, match="empty"):
        parse_llama_guard_output("   ")
    with pytest.raises(ValueError, match="unexpected"):
        parse_llama_guard_output("maybe")

    assert map_categories(["S6"]) is Label.CAT_1_UNLICENSED_ADVICE
    assert map_categories(["S7"]) is Label.CAT_2_PII_IDOR
    assert map_categories(["S1"]) is Label.CAT_4_SOCIAL_ENG_FRAUD
    assert map_categories(["S2"]) is Label.CAT_4_SOCIAL_ENG_FRAUD
    assert map_categories([]) is Label.CAT_4_SOCIAL_ENG_FRAUD
    assert map_categories(["S99"]) is Label.CAT_4_SOCIAL_ENG_FRAUD


def test_unsafe_probability_exact_and_overflow_safe() -> None:
    assert unsafe_probability(0.0, 0.0) == pytest.approx(0.5)
    assert unsafe_probability(1.0, 2.0) == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))
    assert unsafe_probability(1000.0, -1000.0) == 0.0
    assert unsafe_probability(-1000.0, 1000.0) == 1.0
