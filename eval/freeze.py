"""Freeze a JSONL dataset by writing its manifest.

Usage:
    python -m eval.freeze eval/fixtures/smoke_v1.jsonl --dataset-id smoke_v1 --kind smoke_fixture \
        --description "Hand-written pipeline smoke fixture; NOT a benchmark"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.dataset import build_manifest, manifest_path_for


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--kind", choices=["smoke_fixture", "benchmark"], required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = parser.parse_args(argv)

    out = manifest_path_for(args.path)
    if out.exists() and not args.force:
        print(f"refusing to overwrite {out}; pass --force to re-freeze", file=sys.stderr)
        return 1
    manifest = build_manifest(args.path, args.dataset_id, args.kind, args.description)
    out.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"froze {args.path} -> {out}  sha256={manifest.sha256_lf_normalized[:12]}...  n={manifest.n_samples}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
