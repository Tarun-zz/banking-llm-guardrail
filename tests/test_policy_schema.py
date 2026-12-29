"""Schema validation and semantic-digest tests for `config/policy.yaml`."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from bankguard.policy import PolicyError, load_policy
from tests.conftest import REPO_ROOT

POLICY_PATH = REPO_ROOT / "config" / "policy.yaml"


def _raw_policy() -> dict[str, Any]:
    data = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _write_policy(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_repo_policy_validates() -> None:
    loaded = load_policy(POLICY_PATH)
    assert re.fullmatch(r"1\.2\.0\+sha256:[a-f0-9]{8}", loaded.version_string)
    assert "default_retail" in loaded.policy.endpoints
    assert "wealth_education" in loaded.policy.endpoints


def test_digest_is_semantic_not_textual(tmp_path: Path) -> None:
    base = load_policy(POLICY_PATH)
    raw = _raw_policy()
    reformatted = tmp_path / "reformatted.yaml"
    reformatted.write_text(
        "# extra comment\n\n" + yaml.safe_dump(raw, sort_keys=True), encoding="utf-8"
    )
    assert load_policy(reformatted).digest == base.digest

    changed = copy.deepcopy(raw)
    changed["endpoints"]["default_retail"]["routing"]["saferoute_epsilon"] = 0.40
    assert load_policy(_write_policy(tmp_path / "changed.yaml", changed)).digest != base.digest


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update({"unknown_top_level": 123}),
        lambda d: d["pii_and_idor"].update({"redact_before_audit_log": False}),
        lambda d: d["global_sla"].update({"on_fatal_error": "FAIL_OPEN"}),
        lambda d: d["endpoints"]["default_retail"]["routing"].update(
            {"stage1_fast_allow_min_prob": 0.5}
        ),
        lambda d: d["endpoints"]["default_retail"]["streaming_output_guard"].update(
            {"window_size_tokens": 12, "window_stride_tokens": 16}
        ),
        lambda d: d["pii_and_idor"]["strict_account_idor_check"].update(
            {"account_id_patterns": ["[unclosed"]}
        ),
        lambda d: d["endpoints"]["default_retail"].update(
            {"apply_disclaimers": ["nonexistent_disclaimer"]}
        ),
        lambda d: d["endpoints"].pop("default_retail"),
        lambda d: d["fallback_messages"].pop("CAT_1_UNLICENSED_ADVICE"),
    ],
)
def test_invalid_policies_rejected(tmp_path: Path, mutator: Any) -> None:
    bad = copy.deepcopy(_raw_policy())
    mutator(bad)
    with pytest.raises(PolicyError):
        load_policy(_write_policy(tmp_path / "bad.yaml", bad))
