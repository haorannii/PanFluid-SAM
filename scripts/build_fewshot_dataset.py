"""Build private semantic masks and patient manifests for few-shot experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.preprocessing.dataset import build_private_fewshot_dataset
from panfluid_sam.preprocessing.semantics import load_semantic_policy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--semantics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--review-workbook", type=Path)
    args = parser.parse_args()

    summary = build_private_fewshot_dataset(
        input_dir=args.input_dir,
        split_path=args.split,
        output_dir=args.output_dir,
        policy=load_semantic_policy(args.semantics),
        review_workbook=args.review_workbook,
    )
    public_summary = {
        "patient_count": summary["patient_count"],
        "processed_paired_images": summary["processed_paired_images"],
        "split_patient_counts": summary["split_patient_counts"],
        "mapping_status_counts": summary["mapping_status_counts"],
        "pending_mapping_count": summary["pending_mapping_count"],
        "raw_labels": summary["raw_labels"],
        "semantic_classes": summary["semantic_classes"],
        "unmapped_labels": summary["unmapped_labels"],
        "raw_label_overlap": summary["raw_label_overlap"],
        "negative_status": summary["negative_status"],
    }
    print(json.dumps(public_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
