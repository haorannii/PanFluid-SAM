"""Run training-free UniverSeg few-shot inference on a private query split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.fewshot import run_universeg_validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--query-split",
        choices=("validation_query", "test_query"),
        default="validation_query",
    )
    args = parser.parse_args()

    result = run_universeg_validation(
        manifest_path=args.manifest,
        dataset_dir=args.dataset_dir,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        shots=args.shots,
        seed=args.seed,
        input_size=args.input_size,
        threshold=args.threshold,
        device_name=args.device,
        query_split=args.query_split,
    )
    public_result = {**result}
    for experiment in public_result["experiments"]:
        experiment.pop("support_image_ids", None)
        experiment.pop("support_patient_ids", None)
        experiment.pop("patient_dice", None)
        experiment.pop("patient_hd95_pixels", None)
    print(json.dumps(public_result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
