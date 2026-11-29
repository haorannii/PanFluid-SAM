"""Run MedSAM with explicitly labelled query ground-truth box prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.fewshot.medsam import run_medsam_oracle_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--protosam-source-dir", type=Path, required=True)
    parser.add_argument("--medsam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--query-split",
        choices=("validation_query", "test_query"),
        default="validation_query",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-queries", type=int)
    args = parser.parse_args()

    result = run_medsam_oracle_evaluation(
        manifest_path=args.manifest,
        dataset_dir=args.dataset_dir,
        protosam_source_dir=args.protosam_source_dir,
        medsam_checkpoint=args.medsam_checkpoint,
        output_dir=args.output_dir,
        query_split=args.query_split,
        device_name=args.device,
        max_queries=args.max_queries,
    )
    public = dict(result)
    public.pop("oracle_patient_dice", None)
    public.pop("oracle_patient_hd95_pixels", None)
    print(json.dumps(public, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
