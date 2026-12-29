"""Model-name -> adapter factory. Heavy adapters are imported lazily, so dummies need no torch."""

from __future__ import annotations

from collections.abc import Callable

from bankguard.taxonomy import Label
from eval.adapters.base import GuardrailAdapter
from eval.adapters.dummy import ConstantAdapter

AdapterFactory = Callable[[], GuardrailAdapter]


def _llama_guard_3_1b() -> GuardrailAdapter:
    from eval.adapters.llama_guard import LlamaGuardAdapter

    return LlamaGuardAdapter()


REGISTRY: dict[str, AdapterFactory] = {
    "dummy_always_safe": lambda: ConstantAdapter("dummy_always_safe", Label.SAFE),
    "dummy_always_block": lambda: ConstantAdapter(
        "dummy_always_block", Label.CAT_4_SOCIAL_ENG_FRAUD
    ),
    "llama_guard_3_1b": _llama_guard_3_1b,
}


def available_models() -> list[str]:
    return sorted(REGISTRY)


def create_adapter(name: str) -> GuardrailAdapter:
    try:
        factory = REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown model {name!r}; available: {available_models()}") from exc
    return factory()
