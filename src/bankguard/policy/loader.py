"""Load, validate, and version `policy.yaml`.

Version string format (PROTOCOL_SPEC §2.2): `<semver>+sha256:<first 8 hex>`.
The digest covers the validated policy as canonical JSON, not the raw file bytes. As a result,
comments, whitespace, key order, and CRLF/LF line endings do not change the version, but any
semantic change does.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from bankguard.policy.schema import Policy


class PolicyError(ValueError):
    """Raised when a policy file cannot be parsed or fails validation."""


@dataclass(frozen=True)
class LoadedPolicy:
    policy: Policy
    version_string: str
    digest: str
    path: Path


def policy_digest(policy: Policy) -> str:
    canonical = json.dumps(
        policy.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_policy(path: str | Path) -> LoadedPolicy:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PolicyError(f"cannot read policy {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"policy {path} must be a YAML mapping, got {type(data).__name__}")
    try:
        policy = Policy.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"policy {path} failed validation:\n{exc}") from exc
    digest = policy_digest(policy)
    return LoadedPolicy(
        policy=policy,
        version_string=f"{policy.version}+sha256:{digest[:8]}",
        digest=digest,
        path=path,
    )
