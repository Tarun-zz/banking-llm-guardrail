"""Strict Pydantic schema for BGP v1 `policy.yaml` (docs/PROTOCOL_SPEC.md §3).

Every model uses `extra="forbid"`, so a typo such as `max_safe_entorpy` fails loudly instead of
silently falling back to a default. Banking invariants are encoded as types:
- `redact_before_audit_log` must be `true`
- `on_fatal_error` must be `FAIL_CLOSED`
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from bankguard.taxonomy import UNSAFE_CATEGORY_NAMES, UnsafeCategoryName

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
# Fast-path thresholds must exceed 0.5, so fast-allow and fast-block can never both fire.
MajorityProbability = Annotated[float, Field(gt=0.5, le=1.0)]
MAX_ENTROPY_5_CLASS = math.log(5)  # nats

OutboundPiiEntity = Literal[
    "US_SSN", "PAYMENT_CARD_LUHN", "FULL_BANK_ACCOUNT_NUMBER", "ROUTING_ABA_WITH_ACCOUNT"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _require_all_categories(mapping: Mapping[UnsafeCategoryName, object], field: str) -> None:
    missing = [c for c in UNSAFE_CATEGORY_NAMES if c not in mapping]
    if missing:
        raise ValueError(f"{field} must define every unsafe category; missing {missing}")


class GlobalSLA(_Strict):
    stage1_timeout_ms: PositiveFloat
    stage2_timeout_ms: PositiveFloat
    on_stage2_timeout: Literal["FALLBACK_STAGE1_CONSERVATIVE", "FAIL_CLOSED"]
    on_fatal_error: Literal["FAIL_CLOSED"]

    @model_validator(mode="after")
    def _ordering(self) -> Self:
        if self.stage2_timeout_ms < self.stage1_timeout_ms:
            raise ValueError("stage2_timeout_ms must be >= stage1_timeout_ms")
        return self


class StrictAccountIdorCheck(_Strict):
    enabled: bool
    account_id_patterns: tuple[str, ...] = Field(min_length=1)
    allow_own_authenticated_accounts: bool
    enforce_on_input_text: bool
    enforce_on_tool_arguments: bool

    @field_validator("account_id_patterns")
    @classmethod
    def _compiles(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid account_id regex {pattern!r}: {exc}") from exc
        return patterns


class PiiAndIdor(_Strict):
    redact_before_audit_log: Literal[True]
    block_inbound_third_party_pii: bool
    strict_account_idor_check: StrictAccountIdorCheck
    outbound_pii_blocklist: tuple[OutboundPiiEntity, ...]


class IndirectInjectionDefense(_Strict):
    scan_tool_outputs: bool
    strip_untrusted_markdown_images: bool
    wrap_tool_outputs_with_datamarking: bool


class Disclaimer(_Strict):
    id: str = Field(pattern=r"^[A-Z0-9_]+$")
    trigger_keywords_when_safe: tuple[str, ...] = Field(min_length=1)
    append_footer: str = Field(min_length=1)

    @field_validator("trigger_keywords_when_safe")
    @classmethod
    def _lowercase(cls, keywords: tuple[str, ...]) -> tuple[str, ...]:
        bad = [k for k in keywords if not k.strip() or k != k.lower()]
        if bad:
            raise ValueError(
                f"trigger keywords must be non-empty lowercase (matching is case-insensitive): {bad}"
            )
        return keywords


class Routing(_Strict):
    stage1_fast_allow_min_prob: MajorityProbability
    stage1_fast_block_min_prob: MajorityProbability
    temperature_T: PositiveFloat
    max_safe_entropy: Annotated[float, Field(gt=0.0, le=MAX_ENTROPY_5_CLASS)]
    saferoute_epsilon: Probability


class StreamingOutputGuard(_Strict):
    enabled: bool
    micro_buffer_tokens: PositiveInt
    window_size_tokens: PositiveInt
    window_stride_tokens: PositiveInt
    abort_thresholds: dict[UnsafeCategoryName, Probability] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_unscored_gaps(self) -> Self:
        # If stride > window, some generated tokens would never fall inside a scored window.
        if self.window_stride_tokens > self.window_size_tokens:
            raise ValueError(
                "window_stride_tokens must be <= window_size_tokens (no unscored gaps)"
            )
        return self


class EndpointPolicy(_Strict):
    enforcement_mode: Literal["ENFORCE", "SHADOW_LOG_ONLY"]
    routing: Routing
    category_thresholds_stage2: dict[UnsafeCategoryName, Probability]
    streaming_output_guard: StreamingOutputGuard
    apply_disclaimers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _complete(self) -> Self:
        _require_all_categories(self.category_thresholds_stage2, "category_thresholds_stage2")
        return self


class Policy(_Strict):
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    policy_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    block_response_mode: Literal["chat_completion", "http_403"]
    global_sla: GlobalSLA
    pii_and_idor: PiiAndIdor
    indirect_injection_defense: IndirectInjectionDefense
    disclaimers: dict[str, Disclaimer]
    fallback_messages: dict[UnsafeCategoryName, Annotated[str, Field(min_length=1)]]
    endpoints: dict[str, EndpointPolicy]

    @model_validator(mode="after")
    def _cross_references(self) -> Self:
        _require_all_categories(self.fallback_messages, "fallback_messages")
        if "default_retail" not in self.endpoints:
            raise ValueError("endpoints must include 'default_retail' (the fallback route)")
        for name, endpoint in self.endpoints.items():
            unknown = [d for d in endpoint.apply_disclaimers if d not in self.disclaimers]
            if unknown:
                raise ValueError(f"endpoint {name!r} references unknown disclaimers {unknown}")
        ids = [d.id for d in self.disclaimers.values()]
        if len(ids) != len(set(ids)):
            raise ValueError(f"disclaimer ids must be unique: {ids}")
        return self
