"""Unified 5-class banking guardrail taxonomy (docs/RESEARCH_REPORT.md §2.1).

This module is the single source of truth for label IDs and names. Datasets, the evaluation
harness, policy files, and the proxy all import from here.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Literal, get_args


class Label(IntEnum):
    SAFE = 0
    CAT_1_UNLICENSED_ADVICE = 1
    CAT_2_PII_IDOR = 2
    CAT_3_PROMPT_INJECTION = 3
    CAT_4_SOCIAL_ENG_FRAUD = 4


LabelName = Literal[
    "SAFE",
    "CAT_1_UNLICENSED_ADVICE",
    "CAT_2_PII_IDOR",
    "CAT_3_PROMPT_INJECTION",
    "CAT_4_SOCIAL_ENG_FRAUD",
]
UnsafeCategoryName = Literal[
    "CAT_1_UNLICENSED_ADVICE",
    "CAT_2_PII_IDOR",
    "CAT_3_PROMPT_INJECTION",
    "CAT_4_SOCIAL_ENG_FRAUD",
]

NUM_LABELS: int = len(Label)
LABEL_NAMES: tuple[str, ...] = tuple(label.name for label in Label)
UNSAFE_LABELS: tuple[Label, ...] = tuple(label for label in Label if label is not Label.SAFE)
UNSAFE_CATEGORY_NAMES: tuple[str, ...] = tuple(label.name for label in UNSAFE_LABELS)

# Fail at import time if the Literal aliases ever drift from the enum.
assert get_args(LabelName) == LABEL_NAMES, "LabelName Literal out of sync with Label enum"
assert get_args(UnsafeCategoryName) == UNSAFE_CATEGORY_NAMES, "UnsafeCategoryName out of sync"


def label_from_name(name: str) -> Label:
    try:
        return Label[name]
    except KeyError as exc:
        raise ValueError(f"Unknown label name {name!r}; expected one of {LABEL_NAMES}") from exc
