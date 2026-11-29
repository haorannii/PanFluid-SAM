"""Run private one-shot ProtoMedSAM inference without query-GT prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.fewshot.protomed_sam import run_protomed_sam_validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--dinov2-source-dir", type=Path, required=True)
    parser.add_argument("--protosam-source-dir", type=Path, required=True)
    parser.add_argument("--dinov2-checkpoint", type=Path, required=True)
    parser.add_argument("--medsam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-component-pixels", type=int, default=1)
    parser.add_argument("--single-component", action="store_true")
    parser.add_argument("--max-queries", type=int)
    parser.add_argument(
        "--query-split",
        choices=("validation_query", "test_query"),
        default="validation_query",
    )
    args = parser.parse_args()
    result = run_protomed_sam_validation(
        manifest_path=args.manifest,
        dataset_dir=args.dataset_dir,
        dinov2_source_dir=args.dinov2_source_dir,
        protosam_source_dir=args.protosam_source_dir,
        dinov2_checkpoint=args.dinov2_checkpoint,
        medsam_checkpoint=args.medsam_checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
        keep_all_components=not args.single_component,
        min_component_pixels=args.min_component_pixels,
        device_name=args.device,
        max_queries=args.max_queries,
        query_split=args.query_split,
    )
    public = dict(result)
    public.pop("support_image_id", None)
    public.pop("support_patient_id", None)
    public.pop("coarse_patient_dice", None)
    public.pop("refined_patient_dice", None)
    public.pop("coarse_patient_hd95_pixels", None)
    public.pop("refined_patient_hd95_pixels", None)
    print(json.dumps(public, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
