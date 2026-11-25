"""Validate pinned ProtoSAM source and official checkpoint integrity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.fewshot.protosam_assets import validate_protosam_assets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--dino-checkpoint", type=Path, required=True)
    parser.add_argument("--medsam-checkpoint", type=Path, required=True)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()
    report = validate_protosam_assets(
        args.source_dir,
        args.dino_checkpoint,
        args.medsam_checkpoint,
        calculate_sha256=not args.skip_sha256,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ready_for_runtime_smoke_test"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
