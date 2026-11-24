"""Audit LabelMe datasets and rasterize annotations without altering source data."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw

from .config import PreprocessingConfig

SUPPORTED_SHAPES = {"polygon", "rectangle", "circle"}
_OVERLAY_COLOURS = (
    (255, 64, 64),
    (64, 220, 120),
    (70, 130, 255),
    (255, 190, 50),
    (200, 90, 255),
)


def _relative_key(path: Path, root: Path) -> str:
    return path.relative_to(root).with_suffix("").as_posix()


def _files_by_key(root: Path, extensions: Iterable[str], recursive: bool) -> tuple[dict[str, Path], list[str]]:
    allowed = {item.lower() for item in extensions}
    iterator = root.rglob("*") if recursive else root.glob("*")
    result: dict[str, Path] = {}
    collisions: list[str] = []
    for path in sorted(item for item in iterator if item.is_file() and item.suffix.lower() in allowed):
        key = _relative_key(path, root)
        if key in result:
            collisions.append(key)
        else:
            result[key] = path
    return result, collisions


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("annotation root must be a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_labelme_dataset(config: PreprocessingConfig) -> dict[str, Any]:
    """Return a JSON-serializable audit report without modifying input files."""

    root = config.input_dir
    if not root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {root}")

    images, image_collisions = _files_by_key(root, config.image_extensions, config.recursive)
    annotations, json_collisions = _files_by_key(root, (".json",), config.recursive)
    paired_keys = sorted(images.keys() & annotations.keys())
    label_counts: Counter[str] = Counter()
    shape_counts: Counter[str] = Counter()
    patient_counts: Counter[str] = Counter()
    invalid_annotations: list[dict[str, str]] = []
    image_issues: list[dict[str, str]] = []
    size_mismatches: list[dict[str, Any]] = []
    empty_annotations: list[str] = []
    hashes: defaultdict[str, list[str]] = defaultdict(list)
    patient_pattern = re.compile(config.patient_id_regex) if config.patient_id_regex else None

    for key, image_path in sorted(images.items()):
        try:
            hashes[_sha256(image_path)].append(key)
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:  # Pillow exposes several format-specific errors.
            image_issues.append({"key": key, "error": str(exc)})
        if patient_pattern:
            match = patient_pattern.search(key)
            if match:
                patient_id = match.groupdict().get("patient_id") or match.group(0)
                patient_counts[patient_id] += 1

    for key in paired_keys:
        try:
            annotation = _load_json(annotations[key])
            shapes = annotation.get("shapes", [])
            if not isinstance(shapes, list):
                raise ValueError("shapes must be a list")
            if not shapes:
                empty_annotations.append(key)
            for shape in shapes:
                if not isinstance(shape, dict):
                    raise ValueError("each shape must be a JSON object")
                label_counts[str(shape.get("label", ""))] += 1
                shape_counts[str(shape.get("shape_type", "polygon"))] += 1
            with Image.open(images[key]) as image:
                actual_size = [image.width, image.height]
            declared_size = [annotation.get("imageWidth"), annotation.get("imageHeight")]
            if all(isinstance(item, int) for item in declared_size) and actual_size != declared_size:
                size_mismatches.append(
                    {"key": key, "actual_width_height": actual_size, "json_width_height": declared_size}
                )
        except Exception as exc:
            invalid_annotations.append({"key": key, "error": str(exc)})

    duplicate_groups = [keys for keys in hashes.values() if len(keys) > 1]
    return {
        "input_dir": str(root),
        "image_count": len(images),
        "annotation_count": len(annotations),
        "paired_count": len(paired_keys),
        "images_without_json": sorted(images.keys() - annotations.keys()),
        "json_without_images": sorted(annotations.keys() - images.keys()),
        "relative_stem_collisions": sorted(set(image_collisions + json_collisions)),
        "label_shape_counts": dict(sorted(label_counts.items())),
        "shape_type_counts": dict(sorted(shape_counts.items())),
        "unsupported_shape_types": sorted(set(shape_counts) - SUPPORTED_SHAPES),
        "empty_annotations": empty_annotations,
        "invalid_annotations": invalid_annotations,
        "image_issues": image_issues,
        "size_mismatches": size_mismatches,
        "duplicate_image_groups": duplicate_groups,
        "patient_slice_counts": dict(sorted(patient_counts.items())),
        "patient_id_unmatched_count": (
            len(images) - sum(patient_counts.values()) if patient_pattern else None
        ),
    }


def _points(shape: dict[str, Any]) -> list[tuple[float, float]]:
    raw_points = shape.get("points")
    if not isinstance(raw_points, list):
        raise ValueError("shape points must be a list")
    points: list[tuple[float, float]] = []
    for point in raw_points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("every shape point must be [x, y]")
        points.append((float(point[0]), float(point[1])))
    return points


def _draw_shape(draw: ImageDraw.ImageDraw, shape: dict[str, Any], value: int) -> None:
    shape_type = str(shape.get("shape_type", "polygon"))
    points = _points(shape)
    if shape_type == "polygon":
        if len(points) < 3:
            raise ValueError("polygon requires at least three points")
        draw.polygon(points, fill=value)
    elif shape_type == "rectangle":
        if len(points) != 2:
            raise ValueError("rectangle requires exactly two points")
        draw.rectangle((points[0], points[1]), fill=value)
    elif shape_type == "circle":
        if len(points) != 2:
            raise ValueError("circle requires center and edge points")
        centre, edge = points
        radius = math.dist(centre, edge)
        draw.ellipse(
            (centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius),
            fill=value,
        )
    else:
        raise ValueError(f"unsupported shape_type: {shape_type}")


def rasterize_annotation(
    annotation: dict[str, Any],
    image_size: tuple[int, int],
    labels: dict[str, int],
    unknown_label_policy: str = "error",
) -> tuple[Image.Image, list[str]]:
    """Rasterize all configured LabelMe regions into an 8-bit class mask."""

    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    skipped: list[str] = []
    shapes = annotation.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("shapes must be a list")
    for shape in shapes:
        if not isinstance(shape, dict):
            raise ValueError("each shape must be a JSON object")
        label = str(shape.get("label", ""))
        if label not in labels:
            if unknown_label_policy == "skip":
                skipped.append(label)
                continue
            raise ValueError(f"unknown label {label!r}; update the explicit labels mapping")
        _draw_shape(draw, shape, labels[label])
    return mask, skipped


def _make_overlay(image: Image.Image, mask: Image.Image, labels: dict[str, int], alpha: float) -> Image.Image:
    base = image.convert("RGBA")
    colour_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for index, value in enumerate(sorted(labels.values())):
        colour = _OVERLAY_COLOURS[index % len(_OVERLAY_COLOURS)]
        region_alpha = mask.point(lambda pixel, target=value: 255 if pixel == target else 0)
        solid = Image.new("RGBA", base.size, (*colour, round(255 * alpha)))
        colour_layer.alpha_composite(Image.composite(solid, Image.new("RGBA", base.size), region_alpha))
    return Image.alpha_composite(base, colour_layer).convert("RGB")


def convert_labelme_dataset(config: PreprocessingConfig) -> dict[str, Any]:
    """Convert paired annotations to PNG masks and optional overlays."""

    if not config.input_dir.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {config.input_dir}")
    images, image_collisions = _files_by_key(
        config.input_dir, config.image_extensions, config.recursive
    )
    annotations, json_collisions = _files_by_key(config.input_dir, (".json",), config.recursive)
    collisions = sorted(set(image_collisions + json_collisions))
    if collisions:
        raise ValueError(f"relative filename collisions prevent safe conversion: {collisions}")

    masks_root = config.output_dir / "masks"
    overlays_root = config.output_dir / "overlays"
    converted: list[str] = []
    failed: list[dict[str, str]] = []
    skipped_labels: Counter[str] = Counter()

    for key in sorted(images.keys() & annotations.keys()):
        try:
            annotation = _load_json(annotations[key])
            with Image.open(images[key]) as source:
                image = source.copy()
            mask, skipped = rasterize_annotation(
                annotation, image.size, config.labels, config.unknown_label_policy
            )
            mask_path = masks_root / f"{key}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask.save(mask_path)
            if config.save_overlays:
                overlay_path = overlays_root / f"{key}.png"
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                _make_overlay(image, mask, config.labels, config.overlay_alpha).save(overlay_path)
            converted.append(key)
            skipped_labels.update(skipped)
        except Exception as exc:
            failed.append({"key": key, "error": str(exc)})

    return {
        "input_dir": str(config.input_dir),
        "output_dir": str(config.output_dir),
        "paired_count": len(images.keys() & annotations.keys()),
        "converted_count": len(converted),
        "converted": converted,
        "failed": failed,
        "skipped_labels": dict(sorted(skipped_labels.items())),
    }
