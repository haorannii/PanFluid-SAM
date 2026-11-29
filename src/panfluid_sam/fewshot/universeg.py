"""Reproducible training-free UniverSeg validation experiments."""

from __future__ import annotations

import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from panfluid_sam.evaluation import binary_segmentation_metrics


QUERY_SPLITS = ("validation_query", "test_query")


def validate_manifest_patient_isolation(records: list[dict[str, str]]) -> None:
    """Reject manifests that place one patient or image in multiple dataset splits."""

    patient_splits: defaultdict[str, set[str]] = defaultdict(set)
    image_splits: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        patient_id = record.get("patient_id", "").strip()
        image_id = record.get("image_id", "").strip()
        split = record.get("dataset_split", "").strip()
        if not patient_id or not image_id or not split:
            raise ValueError("manifest rows require patient_id, image_id, and dataset_split")
        patient_splits[patient_id].add(split)
        image_splits[image_id].add(split)
    overlapping_patients = [patient for patient, splits in patient_splits.items() if len(splits) > 1]
    overlapping_images = [image for image, splits in image_splits.items() if len(splits) > 1]
    if overlapping_patients:
        raise ValueError("manifest has patients assigned to multiple dataset splits")
    if overlapping_images:
        raise ValueError("manifest has images assigned to multiple dataset splits")


def _load_grayscale(path: str | Path) -> tuple[torch.Tensor, tuple[int, int]]:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum)
    else:
        array = np.zeros_like(array)
    tensor = torch.from_numpy(array).unsqueeze(0)
    return tensor, (array.shape[0], array.shape[1])


def _load_mask(path: str | Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    return torch.from_numpy(array.astype(np.float32)).unsqueeze(0)


def _resize_image(tensor: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False)[0]


def _resize_mask(tensor: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(tensor.unsqueeze(0), size=(size, size), mode="nearest")[0]


def sample_support_records(
    records: list[dict[str, str]], *, shots: int, seed: int
) -> list[dict[str, str]]:
    """Select positive support images with patient-diverse round-robin sampling."""

    if shots < 1:
        raise ValueError("shots must be positive")
    by_patient: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        if record["dataset_split"] == "support_pool" and record["exudate_present"].lower() == "true":
            by_patient[record["patient_id"]].append(record)
    if sum(len(items) for items in by_patient.values()) < shots:
        raise ValueError("not enough positive support images")

    rng = random.Random(seed)
    patient_ids = sorted(by_patient)
    rng.shuffle(patient_ids)
    for patient_id in patient_ids:
        rng.shuffle(by_patient[patient_id])

    selected: list[dict[str, str]] = []
    index = 0
    while len(selected) < shots:
        made_progress = False
        for patient_id in patient_ids:
            items = by_patient[patient_id]
            if index < len(items):
                selected.append(items[index])
                made_progress = True
                if len(selected) == shots:
                    break
        if not made_progress:
            raise ValueError("support sampler exhausted records unexpectedly")
        index += 1
    return selected


def _load_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _load_local_universeg(checkpoint_path: str | Path, device: torch.device) -> torch.nn.Module:
    import universeg

    model = universeg.universeg(pretrained=False)
    state_dict = torch.load(
        Path(checkpoint_path).expanduser().resolve(), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def run_universeg_validation(
    *,
    manifest_path: str | Path,
    dataset_dir: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    shots: Iterable[int] = (1, 3, 5, 10),
    seed: int = 20261125,
    input_size: int = 128,
    threshold: float = 0.5,
    device_name: str = "cuda:0",
    query_split: str = "validation_query",
) -> dict[str, Any]:
    """Run positive-slice-only support/query inference without parameter updates."""

    records = _load_manifest(manifest_path)
    validate_manifest_patient_isolation(records)
    if query_split not in QUERY_SPLITS:
        raise ValueError(f"query_split must be one of {QUERY_SPLITS}")
    query_records = [
        record
        for record in records
        if record["dataset_split"] == query_split
        and record["exudate_present"].lower() == "true"
    ]
    if not query_records:
        raise ValueError(f"no positive {query_split} records found")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    model = _load_local_universeg(checkpoint_path, device)
    dataset_root = Path(dataset_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    experiment_results: list[dict[str, Any]] = []
    for shot_count in shots:
        # Reuse one deterministic ordering so K-shot sets are strict prefixes
        # of larger-shot sets. This isolates the effect of adding support pairs.
        support = sample_support_records(records, shots=int(shot_count), seed=seed)
        support_images: list[torch.Tensor] = []
        support_masks: list[torch.Tensor] = []
        for record in support:
            image, _ = _load_grayscale(record["image_path"])
            mask_path = dataset_root / "masks" / "exudate" / f"{record['image_id']}.png"
            support_images.append(_resize_image(image, input_size))
            support_masks.append(_resize_mask(_load_mask(mask_path), input_size))
        support_image_tensor = torch.stack(support_images).unsqueeze(0).to(device)
        support_mask_tensor = torch.stack(support_masks).unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        slice_rows: list[dict[str, Any]] = []
        elapsed_total = 0.0
        with torch.inference_mode():
            for record in query_records:
                query_image, original_hw = _load_grayscale(record["image_path"])
                target_path = dataset_root / "masks" / "exudate" / f"{record['image_id']}.png"
                target = _load_mask(target_path)[0].numpy().astype(bool)
                query = _resize_image(query_image, input_size).unsqueeze(0).to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                logits = model(query, support_image_tensor, support_mask_tensor)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                elapsed_total += elapsed
                probability = torch.sigmoid(logits)
                restored = F.interpolate(
                    probability,
                    size=original_hw,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                prediction = (restored >= threshold).cpu().numpy()
                metrics = binary_segmentation_metrics(prediction, target)
                slice_rows.append(
                    {
                        "image_id": record["image_id"],
                        "patient_id": record["patient_id"],
                        "runtime_seconds": elapsed,
                        **metrics,
                    }
                )
                prediction_path = destination / f"{shot_count}_shot" / f"{record['image_id']}.png"
                prediction_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(prediction_path)

        patient_values: defaultdict[str, list[float]] = defaultdict(list)
        patient_hd95_values: defaultdict[str, list[float]] = defaultdict(list)
        for row in slice_rows:
            patient_values[row["patient_id"]].append(row["dice"])
            patient_hd95_values[row["patient_id"]].append(row["hd95"])
        patient_dice = {
            patient: float(np.mean(values)) for patient, values in sorted(patient_values.items())
        }
        patient_hd95 = {
            patient: float(np.mean(values))
            for patient, values in sorted(patient_hd95_values.items())
        }
        summary = {
            "shots": int(shot_count),
            "support_patient_count": len({record["patient_id"] for record in support}),
            "support_image_ids": [record["image_id"] for record in support],
            "support_patient_ids": sorted({record["patient_id"] for record in support}),
            "query_patient_count": len(patient_dice),
            "query_image_count": len(slice_rows),
            "mean_dice": float(np.mean([row["dice"] for row in slice_rows])),
            "mean_iou": float(np.mean([row["iou"] for row in slice_rows])),
            "mean_hd95_pixels": float(np.mean([row["hd95"] for row in slice_rows])),
            "mean_precision": float(np.mean([row["precision"] for row in slice_rows])),
            "mean_recall": float(np.mean([row["recall"] for row in slice_rows])),
            "patient_mean_dice": float(np.mean(list(patient_dice.values()))),
            "patient_dice": patient_dice,
            "patient_mean_hd95_pixels": float(np.mean(list(patient_hd95.values()))),
            "patient_hd95_pixels": patient_hd95,
            "total_runtime_seconds": elapsed_total,
            "mean_runtime_seconds_per_slice": elapsed_total / len(slice_rows),
            "peak_gpu_memory_mib": (
                float(torch.cuda.max_memory_allocated(device) / 1024**2)
                if device.type == "cuda"
                else None
            ),
        }
        experiment_results.append(summary)
        with (destination / f"{shot_count}_shot_metrics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(slice_rows[0]))
            writer.writeheader()
            writer.writerows(slice_rows)

    result = {
        "schema_version": 1,
        "model": "UniverSeg",
        "model_version": "v1",
        "task": "Exudate",
        "task_status": "ProvisionalAliasMapping",
        "inference_type": "training-free support/query few-shot inference",
        "query_split": query_split,
        "evaluation_population": f"positive {query_split} slices only",
        "excluded_population": "unpaired images and non-target slices with unconfirmed negative status",
        "seed": seed,
        "input_size": input_size,
        "threshold": threshold,
        "device": str(device),
        "hd95_unit": "pixels (verified spatial spacing unavailable)",
        "hd95_surface": "four-connected inner boundary",
        "empty_mask_policy": "overlap: both-empty=1; empty-target/nonempty-prediction: recall=1, other overlap metrics=0; nonempty-target/empty-prediction: precision=1, other overlap metrics=0. HD95: both-empty=0; exactly-one-empty=image diagonal penalty",
        "experiments": experiment_results,
    }
    (destination / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result
