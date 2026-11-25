"""Build private, patient-safe manifests for few-shot experiments."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .semantics import SemanticPolicy, analyse_and_export_semantic_masks, write_patient_table

IMAGE_EXTENSIONS = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
_CELL_REF = re.compile(r"([A-Z]+)([0-9]+)")


def _normalise_identity_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in value if character.isalnum())


def read_xlsx_first_column(path: str | Path) -> list[str]:
    """Read non-empty first-column values from a simple XLSX without extra dependencies."""

    workbook_path = Path(path).expanduser().resolve()
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(workbook_path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("x:si", namespace):
                shared.append("".join(node.text or "" for node in item.findall(".//x:t", namespace)))
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    values: list[str] = []
    for cell in sheet.findall(".//x:c", namespace):
        reference = cell.attrib.get("r", "")
        match = _CELL_REF.fullmatch(reference)
        if not match or match.group(1) != "A":
            continue
        value_node = cell.find("x:v", namespace)
        inline_node = cell.find("x:is/x:t", namespace)
        if inline_node is not None:
            value = inline_node.text or ""
        elif value_node is None:
            value = ""
        elif cell.attrib.get("t") == "s":
            value = shared[int(value_node.text or "0")]
        else:
            value = value_node.text or ""
        value = value.strip()
        if value:
            values.append(value)
    return values


def verify_directory_mapping(
    directory_names: Iterable[str], review_names: Iterable[str]
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Match exact normalized names only; surface all ambiguous rows as Pending."""

    directories = list(directory_names)
    review = list(review_names)
    if review and _normalise_identity_text(review[0]) in {
        "患者姓名",
        "patient",
        "patientname",
    }:
        review = review[1:]
    normalized_review: dict[str, list[str]] = {}
    for name in review:
        normalized_review.setdefault(_normalise_identity_text(name), []).append(name)

    status: dict[str, str] = {}
    pending: list[dict[str, Any]] = []
    for directory in directories:
        normalized = _normalise_identity_text(directory)
        exact = normalized_review.get(normalized, [])
        if len(exact) == 1:
            status[directory] = "VerifiedExactNormalized"
        else:
            status[directory] = "Pending"
            pending.append(
                {
                    "directory": directory,
                    "reason": "No unique exact normalized match in review workbook",
                }
            )
    return status, pending


def discover_fewshot_records(
    input_dir: str | Path,
    split: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Discover paired images per patient and assign stable anonymous IDs."""

    root = Path(input_dir).expanduser().resolve()
    patient_dirs = sorted((item for item in root.iterdir() if item.is_dir()), key=lambda p: p.name)
    anonymous = {directory.name: f"P{index:03d}" for index, directory in enumerate(patient_dirs, 1)}
    split_by_patient = {
        patient: split_name
        for split_name, patients in (
            ("support_pool", split["train_patients"]),
            ("validation_query", split["validation_patients"]),
            ("test_query", split["test_patients"]),
        )
        for patient in patients
    }
    if set(anonymous) != set(split_by_patient):
        raise ValueError("split patient keys do not match current patient directories")

    records: list[dict[str, Any]] = []
    for patient_dir in patient_dirs:
        images: dict[str, Path] = {}
        annotations: dict[str, Path] = {}
        for path in sorted(item for item in patient_dir.rglob("*") if item.is_file()):
            relative_stem = path.relative_to(patient_dir).with_suffix("").as_posix()
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                if relative_stem in images:
                    raise ValueError(f"multiple image files share a relative stem in {patient_dir.name}")
                images[relative_stem] = path
            elif path.suffix.lower() == ".json":
                annotations[relative_stem] = path
        for relative_stem in sorted(images.keys() & annotations.keys()):
            patient_id = anonymous[patient_dir.name]
            records.append(
                {
                    "patient_id": patient_id,
                    "original_directory": patient_dir.name,
                    "dataset_split": split_by_patient[patient_dir.name],
                    "image_id": f"{patient_id}/{relative_stem}",
                    "image_path": str(images[relative_stem]),
                    "annotation_path": str(annotations[relative_stem]),
                }
            )
    return records, anonymous


def build_private_fewshot_dataset(
    *,
    input_dir: str | Path,
    split_path: str | Path,
    output_dir: str | Path,
    policy: SemanticPolicy,
    review_workbook: str | Path | None = None,
) -> dict[str, Any]:
    """Export private masks, manifest, patient table and aggregate statistics."""

    destination = Path(output_dir).expanduser().resolve()
    split = json.loads(Path(split_path).expanduser().resolve().read_text(encoding="utf-8"))
    records, anonymous = discover_fewshot_records(input_dir, split)
    report = analyse_and_export_semantic_masks(
        records,
        output_dir=destination,
        policy=policy,
        save_overlays=True,
    )

    mapping_status = {name: "NotChecked" for name in anonymous}
    pending: list[dict[str, Any]] = []
    if review_workbook is not None:
        review_names = read_xlsx_first_column(review_workbook)
        mapping_status, pending = verify_directory_mapping(anonymous, review_names)

    class_aliases = {
        semantic_class.name: set(semantic_class.aliases) for semantic_class in policy.classes
    }
    patient_summary: dict[str, dict[str, Any]] = {}
    manifest_rows: list[dict[str, Any]] = []
    for original_directory, anonymous_id in anonymous.items():
        patient_summary[anonymous_id] = {
            "anonymous_patient_id": anonymous_id,
            "original_directory": original_directory,
            "dataset_split": "",
            "total_ct_images": 0,
            "annotated_images": 0,
            "pancreas_annotated_slices": 0,
            "exudate_annotated_slices": 0,
            "mapping_verification_status": mapping_status[original_directory],
        }

    root = Path(input_dir).expanduser().resolve()
    for original_directory, anonymous_id in anonymous.items():
        patient_dir = root / original_directory
        patient_summary[anonymous_id]["total_ct_images"] = sum(
            1
            for path in patient_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    for record in records:
        annotation = json.loads(Path(record["annotation_path"]).read_text(encoding="utf-8"))
        labels = {str(shape.get("label", "")).strip() for shape in annotation.get("shapes", [])}
        summary = patient_summary[record["patient_id"]]
        summary["dataset_split"] = record["dataset_split"]
        summary["annotated_images"] += 1
        for class_name, aliases in class_aliases.items():
            if labels & aliases:
                key = f"{class_name}_annotated_slices"
                if key in summary:
                    summary[key] += 1
        manifest_rows.append(
            {
                **record,
                "pancreas_present": bool(labels & class_aliases.get("pancreas", set())),
                "exudate_present": bool(labels & class_aliases.get("exudate", set())),
                "negative_status": "Unknown",
            }
        )

    manifest_path = destination / "fewshot_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    write_patient_table(destination / "patient_classification.csv", patient_summary.values())
    (destination / "mapping_questions.json").write_text(
        json.dumps(pending, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    aggregate = {
        **report,
        "patient_count": len(anonymous),
        "split_patient_counts": {
            "support_pool": len(split["train_patients"]),
            "validation_query": len(split["validation_patients"]),
            "test_query": len(split["test_patients"]),
        },
        "mapping_status_counts": {
            key: sum(1 for value in mapping_status.values() if value == key)
            for key in sorted(set(mapping_status.values()))
        },
        "pending_mapping_count": len(pending),
    }
    (destination / "dataset_summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return aggregate
