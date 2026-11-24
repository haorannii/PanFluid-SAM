"""Leakage-safe patient-level splitting and nested low-data subsets."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable


def discover_patient_records(
    input_dir: str | Path,
    image_extensions: Iterable[str] = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"),
) -> list[dict[str, Any]]:
    """Summarize each immediate subdirectory as one private patient key."""

    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {root}")
    allowed = {item.lower() if item.startswith(".") else f".{item.lower()}" for item in image_extensions}
    records: list[dict[str, Any]] = []
    for patient_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name):
        files = [path for path in patient_dir.rglob("*") if path.is_file()]
        image_stems = {
            path.relative_to(patient_dir).with_suffix("").as_posix()
            for path in files
            if path.suffix.lower() in allowed
        }
        json_stems = {
            path.relative_to(patient_dir).with_suffix("").as_posix()
            for path in files
            if path.suffix.lower() == ".json"
        }
        records.append(
            {
                "patient_key": patient_dir.name,
                "image_count": len(image_stems),
                "annotation_count": len(json_stems),
                "paired_count": len(image_stems & json_stems),
            }
        )
    if not records:
        raise ValueError(f"no patient subdirectories found in: {root}")
    return records


def build_patient_split(
    records: list[dict[str, Any]],
    *,
    seed: int,
    validation_patients: int,
    test_patients: int,
    subset_sizes: Iterable[int] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Create fixed validation/test groups and nested training-patient subsets."""

    patient_keys = [str(record["patient_key"]) for record in records]
    if len(patient_keys) != len(set(patient_keys)):
        raise ValueError("patient keys must be unique")
    if validation_patients < 1 or test_patients < 1:
        raise ValueError("validation_patients and test_patients must both be positive")
    if validation_patients + test_patients >= len(patient_keys):
        raise ValueError("the split must leave at least one training patient")

    shuffled = sorted(patient_keys)
    random.Random(seed).shuffle(shuffled)
    test = shuffled[:test_patients]
    validation = shuffled[test_patients : test_patients + validation_patients]
    train = shuffled[test_patients + validation_patients :]

    subset_order = train.copy()
    random.Random(seed + 1).shuffle(subset_order)
    nested: dict[str, list[str]] = {}
    for size in sorted(set(int(item) for item in subset_sizes)):
        if size < 1:
            raise ValueError("training subset sizes must be positive")
        if size <= len(subset_order):
            nested[str(size)] = subset_order[:size]
    nested["all"] = subset_order

    record_by_key = {str(record["patient_key"]): record for record in records}
    split = {
        "schema_version": 1,
        "seed": seed,
        "patient_key_definition": "immediate subdirectory name",
        "train_patients": train,
        "validation_patients": validation,
        "test_patients": test,
        "nested_train_subsets": nested,
        "patient_records": [record_by_key[key] for key in sorted(patient_keys)],
    }
    validate_patient_split(split)
    return split


def validate_patient_split(split: dict[str, Any]) -> None:
    """Raise if groups overlap, omit patients, or training subsets are not nested."""

    train = set(split["train_patients"])
    validation = set(split["validation_patients"])
    test = set(split["test_patients"])
    if train & validation or train & test or validation & test:
        raise ValueError("patient leakage detected between train, validation, and test")

    recorded = {str(item["patient_key"]) for item in split["patient_records"]}
    if train | validation | test != recorded:
        raise ValueError("split groups must cover every recorded patient exactly once")

    previous: set[str] = set()
    for name, patients in split["nested_train_subsets"].items():
        current = set(patients)
        if not current <= train:
            raise ValueError(f"training subset {name!r} contains a non-training patient")
        if name != "all" and not previous <= current:
            raise ValueError("numeric training subsets must be nested")
        if len(current) != len(patients):
            raise ValueError(f"training subset {name!r} contains duplicate patients")
        previous = current
    if set(split["nested_train_subsets"]["all"]) != train:
        raise ValueError("the 'all' training subset must contain every training patient")
