"""Portable YAML configuration for LabelMe preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PreprocessingConfig:
    input_dir: Path
    output_dir: Path
    labels: dict[str, int]
    recursive: bool = True
    image_extensions: tuple[str, ...] = (
        ".bmp",
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
    )
    patient_id_regex: str | None = None
    unknown_label_policy: str = "error"
    save_overlays: bool = True
    overlay_alpha: float = 0.45


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _validate_labels(labels: Any) -> dict[str, int]:
    if not isinstance(labels, dict) or not labels:
        raise ValueError("labels must be a non-empty mapping of class names to mask values")
    validated: dict[str, int] = {}
    for name, value in labels.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("every label name must be a non-empty string")
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 255:
            raise ValueError(f"label {name!r} must have an integer value from 1 to 255")
        validated[name] = value
    if len(set(validated.values())) != len(validated):
        raise ValueError("label mask values must be unique")
    return validated


def load_preprocessing_config(path: str | Path) -> PreprocessingConfig:
    """Load and validate a preprocessing configuration file."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    dataset = raw.get("dataset", {})
    conversion = raw.get("conversion", {})
    if "input_dir" not in dataset or "output_dir" not in dataset:
        raise ValueError("dataset.input_dir and dataset.output_dir are required")

    extensions = tuple(str(item).lower() for item in dataset.get("image_extensions", []))
    if not extensions:
        extensions = PreprocessingConfig.__dataclass_fields__["image_extensions"].default
    extensions = tuple(item if item.startswith(".") else f".{item}" for item in extensions)

    policy = str(conversion.get("unknown_label_policy", "error"))
    if policy not in {"error", "skip"}:
        raise ValueError("conversion.unknown_label_policy must be 'error' or 'skip'")
    alpha = float(conversion.get("overlay_alpha", 0.45))
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("conversion.overlay_alpha must be between 0 and 1")

    return PreprocessingConfig(
        input_dir=_resolve_path(str(dataset["input_dir"]), config_path.parent),
        output_dir=_resolve_path(str(dataset["output_dir"]), config_path.parent),
        labels=_validate_labels(raw.get("labels")),
        recursive=bool(dataset.get("recursive", True)),
        image_extensions=extensions,
        patient_id_regex=dataset.get("patient_id_regex"),
        unknown_label_policy=policy,
        save_overlays=bool(conversion.get("save_overlays", True)),
        overlay_alpha=alpha,
    )
