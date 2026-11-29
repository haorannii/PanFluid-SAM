"""Prompted MedSAM controls for PanFluid-SAM.

The oracle evaluator intentionally uses each query ground-truth mask to create
one tight bounding-box prompt. It is therefore an upper-bound prompt control,
not automatic segmentation and not a training-free few-shot method.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from panfluid_sam.evaluation import binary_segmentation_metrics
from panfluid_sam.fewshot.protomed_sam import (
    _load_manifest,
    _metric_summary,
    _release_model,
    load_binary_mask,
    load_medsam_vit_b,
    load_rgb,
    refine_with_medsam,
)
from panfluid_sam.fewshot.universeg import QUERY_SPLITS, validate_manifest_patient_isolation


def tight_mask_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return one inclusive xyxy box enclosing all foreground pixels."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    y_coordinates, x_coordinates = np.nonzero(binary)
    if not x_coordinates.size:
        return None
    return (
        int(x_coordinates.min()),
        int(y_coordinates.min()),
        int(x_coordinates.max()),
        int(y_coordinates.max()),
    )


def run_medsam_oracle_evaluation(
    *,
    manifest_path: str | Path,
    dataset_dir: str | Path,
    protosam_source_dir: str | Path,
    medsam_checkpoint: str | Path,
    output_dir: str | Path,
    query_split: str = "validation_query",
    medsam_input_size: int = 1024,
    threshold: float = 0.5,
    device_name: str = "cuda:0",
    max_queries: int | None = None,
) -> dict[str, Any]:
    """Evaluate MedSAM with a ground-truth-derived query box prompt."""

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
    if max_queries is not None:
        query_records = query_records[:max_queries]
    if not query_records:
        raise ValueError(f"no positive {query_split} records found")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    dataset_root = Path(dataset_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    model = load_medsam_vit_b(protosam_source_dir, medsam_checkpoint, device)
    rows: list[dict[str, Any]] = []
    for record in query_records:
        image = load_rgb(record["image_path"])
        target_path = dataset_root / "masks" / "exudate" / f"{record['image_id']}.png"
        target = load_binary_mask(target_path)
        box = tight_mask_box(target)
        if box is None:
            raise ValueError("positive query record has an empty target mask")
        prediction, _, predicted_ious, runtime = refine_with_medsam(
            model,
            image,
            [box],
            device,
            input_size=medsam_input_size,
            threshold=threshold,
        )
        rows.append(
            {
                "image_id": record["image_id"],
                "patient_id": record["patient_id"],
                "runtime_seconds": runtime,
                "medsam_predicted_iou": float(predicted_ious[0]),
                **binary_segmentation_metrics(prediction, target),
            }
        )
        output_path = destination / "predictions" / f"{record['image_id']}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(prediction.astype(np.uint8) * 255).save(output_path)

    peak_memory = (
        float(torch.cuda.max_memory_allocated(device) / 1024**2)
        if device.type == "cuda"
        else None
    )
    _release_model(model, device)
    with (destination / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result: dict[str, Any] = {
        "schema_version": 1,
        "model": "MedSAM ViT-B",
        "inference_type": "prompted segmentation control",
        "task": "Exudate",
        "task_status": "ProvisionalAliasMapping",
        "query_split": query_split,
        "evaluation_population": f"positive {query_split} slices only",
        "prompt_type": "Ground-truth Box Prompt (Oracle Prompt)",
        "prompt_source": "one tight box enclosing the complete query ground-truth mask",
        "uses_query_ground_truth": True,
        "automatic_segmentation": False,
        "box_perturbation_pixels": 0,
        "query_patient_count": len({row["patient_id"] for row in rows}),
        "query_image_count": len(rows),
        "medsam_input_size": medsam_input_size,
        "threshold": threshold,
        "total_runtime_seconds": float(sum(row["runtime_seconds"] for row in rows)),
        "mean_runtime_seconds_per_slice": float(np.mean([row["runtime_seconds"] for row in rows])),
        "peak_gpu_memory_mib": peak_memory,
        "hd95_unit": "pixels (verified spatial spacing unavailable)",
        "hd95_surface": "four-connected inner boundary",
        "empty_mask_policy": "overlap: both-empty=1; HD95: both-empty=0 and exactly-one-empty=image diagonal penalty",
        **_metric_summary(rows, "oracle"),
    }
    (destination / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result
