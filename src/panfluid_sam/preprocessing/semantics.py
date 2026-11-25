"""Semantic LabelMe analysis and independent binary-mask generation."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image, ImageDraw

from .labelme import _draw_shape


@dataclass(frozen=True)
class SemanticClass:
    """One medical target and the raw LabelMe labels provisionally mapped to it."""

    name: str
    aliases: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class SemanticPolicy:
    """Explicit, auditable mapping from raw labels to semantic targets."""

    classes: tuple[SemanticClass, ...]
    unmapped_label_policy: str = "report"

    @property
    def alias_to_class(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for semantic_class in self.classes:
            for alias in semantic_class.aliases:
                if alias in result:
                    raise ValueError(f"raw label {alias!r} is mapped to more than one class")
                result[alias] = semantic_class.name
        return result


def load_semantic_policy(path: str | Path) -> SemanticPolicy:
    """Load a semantic-label policy without inferring classes from colours."""

    policy_path = Path(path).expanduser().resolve()
    with policy_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    raw_classes = raw.get("semantic_classes")
    if not isinstance(raw_classes, dict) or not raw_classes:
        raise ValueError("semantic_classes must be a non-empty mapping")

    classes: list[SemanticClass] = []
    for name, config in raw_classes.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(config, dict):
            raise ValueError("each semantic class must have a non-empty name and mapping")
        aliases = config.get("aliases")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"semantic class {name!r} must define at least one alias")
        clean_aliases = tuple(str(alias).strip() for alias in aliases)
        if any(not alias for alias in clean_aliases):
            raise ValueError(f"semantic class {name!r} contains an empty alias")
        classes.append(
            SemanticClass(
                name=name.strip(),
                aliases=clean_aliases,
                status=str(config.get("status", "Unverified")),
            )
        )

    policy = SemanticPolicy(
        classes=tuple(classes),
        unmapped_label_policy=str(raw.get("unmapped_label_policy", "report")),
    )
    if policy.unmapped_label_policy not in {"error", "report"}:
        raise ValueError("unmapped_label_policy must be 'error' or 'report'")
    policy.alias_to_class
    return policy


def _binary_shape_mask(shape: dict[str, Any], image_size: tuple[int, int]) -> Image.Image:
    mask = Image.new("1", image_size, 0)
    _draw_shape(ImageDraw.Draw(mask), shape, 1)
    return mask


def rasterize_semantic_masks(
    annotation: dict[str, Any],
    image_size: tuple[int, int],
    policy: SemanticPolicy,
) -> tuple[dict[str, Image.Image], Counter[str]]:
    """Create one independent binary mask per class and report unmapped labels."""

    masks = {item.name: Image.new("1", image_size, 0) for item in policy.classes}
    unmapped: Counter[str] = Counter()
    alias_to_class = policy.alias_to_class
    shapes = annotation.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("shapes must be a list")

    for shape in shapes:
        if not isinstance(shape, dict):
            raise ValueError("each shape must be a JSON object")
        label = str(shape.get("label", "")).strip()
        class_name = alias_to_class.get(label)
        if class_name is None:
            unmapped[label] += 1
            if policy.unmapped_label_policy == "error":
                raise ValueError(f"unmapped raw label {label!r}")
            continue
        masks[class_name] = Image.fromarray(
            _logical_or(masks[class_name], _binary_shape_mask(shape, image_size))
        ).convert("1")
    return masks, unmapped


def _logical_or(left: Image.Image, right: Image.Image) -> Any:
    import numpy as np

    return (np.asarray(left, dtype=bool) | np.asarray(right, dtype=bool)).astype("uint8") * 255


def _pixel_count(mask: Image.Image) -> int:
    import numpy as np

    return int(np.count_nonzero(np.asarray(mask)))


def analyse_and_export_semantic_masks(
    records: Iterable[dict[str, Any]],
    *,
    output_dir: str | Path,
    policy: SemanticPolicy,
    save_overlays: bool = True,
) -> dict[str, Any]:
    """Analyse annotations and export private masks from pre-resolved records.

    Each record requires ``patient_id``, ``image_id``, ``image_path`` and
    ``annotation_path``. Paths and identifiers are intentionally omitted from
    the returned aggregate report.
    """

    import numpy as np

    destination = Path(output_dir).expanduser().resolve()
    raw_polygon_counts: Counter[str] = Counter()
    raw_image_sets: defaultdict[str, set[str]] = defaultdict(set)
    raw_patient_sets: defaultdict[str, set[str]] = defaultdict(set)
    raw_area_pixels: defaultdict[str, list[int]] = defaultdict(list)
    class_slice_counts: Counter[str] = Counter()
    class_patient_sets: defaultdict[str, set[str]] = defaultdict(set)
    class_area_pixels: defaultdict[str, list[int]] = defaultdict(list)
    unmapped_counts: Counter[str] = Counter()
    overlap_pixels: Counter[str] = Counter()
    overlap_images: Counter[str] = Counter()
    processed = 0

    for record in records:
        patient_id = str(record["patient_id"])
        image_id = str(record["image_id"])
        image_path = Path(record["image_path"])
        annotation_path = Path(record["annotation_path"])
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        with Image.open(image_path) as source:
            image = source.convert("L")

        raw_masks: dict[str, Image.Image] = {}
        for shape in annotation.get("shapes", []):
            label = str(shape.get("label", "")).strip()
            raw_polygon_counts[label] += 1
            raw_image_sets[label].add(image_id)
            raw_patient_sets[label].add(patient_id)
            shape_mask = _binary_shape_mask(shape, image.size)
            raw_area_pixels[label].append(_pixel_count(shape_mask))
            previous = raw_masks.get(label, Image.new("1", image.size, 0))
            raw_masks[label] = Image.fromarray(_logical_or(previous, shape_mask)).convert("1")

        for left, right in combinations(sorted(raw_masks), 2):
            overlap = int(
                np.count_nonzero(
                    np.asarray(raw_masks[left], dtype=bool)
                    & np.asarray(raw_masks[right], dtype=bool)
                )
            )
            if overlap:
                key = f"{left}__AND__{right}"
                overlap_pixels[key] += overlap
                overlap_images[key] += 1

        semantic_masks, unmapped = rasterize_semantic_masks(annotation, image.size, policy)
        unmapped_counts.update(unmapped)
        for class_name, mask in semantic_masks.items():
            area = _pixel_count(mask)
            class_area_pixels[class_name].append(area)
            if area:
                class_slice_counts[class_name] += 1
                class_patient_sets[class_name].add(patient_id)
            mask_path = destination / "masks" / class_name / f"{image_id}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask.convert("L").save(mask_path)

            if save_overlays and area:
                colour = (255, 64, 64, 120) if class_name.lower() == "exudate" else (64, 220, 120, 120)
                overlay = image.convert("RGBA")
                layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
                layer.paste(colour, mask=mask.convert("L"))
                overlay_path = destination / "qc" / class_name / f"{image_id}.png"
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                Image.alpha_composite(overlay, layer).convert("RGB").save(overlay_path)
        processed += 1

    def describe(values: list[int]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
        array = np.asarray(values, dtype=np.float64)
        return {
            "count": int(array.size),
            "min": int(array.min()),
            "median": float(np.median(array)),
            "mean": float(array.mean()),
            "max": int(array.max()),
        }

    raw_labels = {
        label: {
            "polygon_count": raw_polygon_counts[label],
            "image_count": len(raw_image_sets[label]),
            "patient_count": len(raw_patient_sets[label]),
            "polygon_area_pixels": describe(raw_area_pixels[label]),
        }
        for label in sorted(raw_polygon_counts)
    }
    semantic_classes = {
        item.name: {
            "mapping_status": item.status,
            "aliases": list(item.aliases),
            "positive_slice_count": class_slice_counts[item.name],
            "positive_patient_count": len(class_patient_sets[item.name]),
            "slice_area_pixels_including_zero": describe(class_area_pixels[item.name]),
            "positive_slice_area_pixels": describe(
                [value for value in class_area_pixels[item.name] if value > 0]
            ),
        }
        for item in policy.classes
    }
    report = {
        "schema_version": 1,
        "processed_paired_images": processed,
        "raw_labels": raw_labels,
        "semantic_classes": semantic_classes,
        "unmapped_labels": dict(sorted(unmapped_counts.items())),
        "raw_label_overlap": {
            key: {"image_count": overlap_images[key], "pixel_count": overlap_pixels[key]}
            for key in sorted(overlap_pixels)
        },
        "negative_status": "Unknown unless the annotation protocol confirms exhaustive target review",
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "semantic_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def write_patient_table(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a private, machine-readable patient table with stable columns."""

    columns = [
        "anonymous_patient_id",
        "original_directory",
        "dataset_split",
        "total_ct_images",
        "annotated_images",
        "pancreas_annotated_slices",
        "exudate_annotated_slices",
        "mapping_verification_status",
    ]
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
