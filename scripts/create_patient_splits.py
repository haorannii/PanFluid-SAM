"""Create a private patient-level split manifest with nested training subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.preprocessing import build_patient_split, discover_patient_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--validation-patients", type=int, default=3)
    parser.add_argument("--test-patients", type=int, default=3)
    parser.add_argument("--subset-sizes", type=int, nargs="+", default=[1, 3, 5, 10])
    args = parser.parse_args()

    records = discover_patient_records(args.input_dir)
    split = build_patient_split(
        records,
        seed=args.seed,
        validation_patients=args.validation_patients,
        test_patients=args.test_patients,
        subset_sizes=args.subset_sizes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "seed": split["seed"],
        "train_patients": len(split["train_patients"]),
        "validation_patients": len(split["validation_patients"]),
        "test_patients": len(split["test_patients"]),
        "nested_train_subset_sizes": {
            name: len(patients) for name, patients in split["nested_train_subsets"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
