"""Portable training-free ProtoMedSAM inference for PanFluid-SAM.

The implementation follows the official ProtoSAM inference path while keeping
the existing Windows PyTorch environment intact. Query ground truth is never
used to create prompts, select support images, or choose a candidate mask.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from panfluid_sam.evaluation import binary_segmentation_metrics
from panfluid_sam.fewshot.universeg import (
    QUERY_SPLITS,
    sample_support_records,
    validate_manifest_patient_isolation,
)


DINOV2_MEAN = (0.485, 0.456, 0.406)
DINOV2_STD = (0.229, 0.224, 0.225)
DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD = 0.95
ALP_BACKGROUND_COVERAGE_THRESHOLD = 0.95
ALP_POOLING_OFFICIAL_VALIDATION = "official_validation"
ALP_POOLING_LEGACY_GRID = "legacy_grid"
ALP_POOLING_MODES = (
    ALP_POOLING_OFFICIAL_VALIDATION,
    ALP_POOLING_LEGACY_GRID,
)
ALP_OFFICIAL_VALIDATION_WINDOW_SIZE = 2


def validate_alp_foreground_coverage_threshold(value: float) -> float:
    """Validate an ALP foreground coverage threshold in the interval (0, 1]."""

    threshold = float(value)
    if not np.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError(
            "ALP foreground coverage threshold must be finite and in the interval (0, 1]"
        )
    return threshold


def load_rgb(path: str | Path) -> np.ndarray:
    """Load one image as RGB float32 in [0, 1] without assuming HU values."""

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum)
    else:
        array = np.zeros_like(array)
    return array


def load_binary_mask(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8) > 0


def image_to_dinov2_tensor(image: np.ndarray, size: int = 672) -> torch.Tensor:
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(DINOV2_MEAN, dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(DINOV2_STD, dtype=tensor.dtype).view(1, 3, 1, 1)
    return (tensor - mean) / std


def load_dinov2_vitl14(
    source_dir: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    """Load the official local DINOv2 hub model with an explicit checkpoint."""

    source = Path(source_dir).expanduser().resolve()
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not (source / "hubconf.py").is_file():
        raise FileNotFoundError(f"DINOv2 hubconf.py not found under {source}")
    model = torch.hub.load(
        str(source),
        "dinov2_vitl14",
        source="local",
        pretrained=False,
        trust_repo=True,
    )
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def load_medsam_vit_b(
    protosam_source_dir: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    """Load MedSAM using the Segment Anything code vendored by ProtoSAM."""

    source = Path(protosam_source_dir).expanduser().resolve()
    models_dir = source / "models"
    if not (models_dir / "segment_anything" / "__init__.py").is_file():
        raise FileNotFoundError(f"ProtoSAM Segment Anything source not found under {models_dir}")
    models_text = str(models_dir)
    if models_text not in sys.path:
        sys.path.insert(0, models_text)
    from segment_anything import sam_model_registry

    model = sam_model_registry["vit_b"](
        checkpoint=str(Path(checkpoint_path).expanduser().resolve())
    )
    return model.to(device).eval()


@torch.inference_mode()
def extract_dinov2_features(model: torch.nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    output = model.forward_features(tensor)
    tokens = output["x_norm_patchtokens"]
    side = int(tokens.shape[1] ** 0.5)
    if side * side != tokens.shape[1]:
        raise ValueError("DINOv2 patch-token count is not square")
    return tokens.permute(0, 2, 1).reshape(tokens.shape[0], tokens.shape[2], side, side)


def _normalise_channels(tensor: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return tensor / tensor.norm(dim=1, keepdim=True).clamp_min(eps)


def _prototype_score(query: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    if prototypes.numel() == 0:
        raise ValueError("prototype set is empty")
    similarities = F.conv2d(_normalise_channels(query), prototypes[:, :, None, None]) * 20.0
    return (similarities.softmax(dim=1) * similarities).sum(dim=1, keepdim=True)


def prototype_logits(
    support_features: torch.Tensor,
    support_mask: torch.Tensor,
    query_features: torch.Tensor,
    *,
    pooling_mode: str = ALP_POOLING_LEGACY_GRID,
    prototype_grid_size: int = 8,
    foreground_coverage_threshold: float = DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD,
) -> tuple[torch.Tensor, dict[str, int | str]]:
    """Run one-shot ALP local/global prototype matching.

    ``official_validation`` uses the pinned ProtoSAM validation window
    ``val_wsize=2``. ``legacy_grid`` preserves the historical PanFluid-SAM
    target-grid implementation used by the 6x6-window/8x8-grid baseline.
    """

    foreground_coverage_threshold = validate_alp_foreground_coverage_threshold(
        foreground_coverage_threshold
    )
    if support_features.shape[0] != 1 or query_features.shape[0] != 1:
        raise ValueError("official one-shot path expects one support and one query image")
    if pooling_mode not in ALP_POOLING_MODES:
        raise ValueError(f"pooling_mode must be one of {ALP_POOLING_MODES}")
    feature_hw = support_features.shape[-2:]
    if feature_hw[0] != feature_hw[1]:
        raise ValueError("feature map must be square")
    if pooling_mode == ALP_POOLING_OFFICIAL_VALIDATION:
        kernel = ALP_OFFICIAL_VALIDATION_WINDOW_SIZE
        if feature_hw[0] % kernel:
            raise ValueError(
                "feature map must be divisible by the official validation window size"
            )
    else:
        if prototype_grid_size <= 0 or feature_hw[0] % prototype_grid_size:
            raise ValueError(
                "feature map must be divisible by prototype_grid_size in legacy_grid mode"
            )
        kernel = feature_hw[0] // prototype_grid_size
    mask = F.interpolate(support_mask.float(), size=feature_hw, mode="nearest")
    background = 1.0 - mask
    pooled_features = F.avg_pool2d(support_features, kernel)

    def local_prototypes(
        region: torch.Tensor, coverage_threshold: float
    ) -> torch.Tensor:
        pooled_region = F.avg_pool2d(region, kernel)
        flattened = pooled_features.permute(0, 2, 3, 1).reshape(-1, support_features.shape[1])
        return flattened[pooled_region.reshape(-1) > coverage_threshold]

    foreground_local = local_prototypes(mask, foreground_coverage_threshold)
    foreground_global = (support_features * mask).sum(dim=(-1, -2)) / (
        mask.sum(dim=(-1, -2)) + 1e-5
    )
    if foreground_local.numel():
        foreground = torch.cat((foreground_local, foreground_global), dim=0)
        foreground_mode = "gridconv+"
    else:
        foreground = foreground_global
        foreground_mode = "mask"

    # The ablation changes only foreground selection. Keeping the background
    # threshold fixed makes the foreground threshold the sole algorithmic
    # variable and preserves the original behaviour at the 0.95 default.
    background_local = local_prototypes(background, ALP_BACKGROUND_COVERAGE_THRESHOLD)
    if background_local.numel():
        background_prototypes = background_local
    else:
        background_prototypes = (support_features * background).sum(dim=(-1, -2)) / (
            background.sum(dim=(-1, -2)) + 1e-5
        )

    foreground = _normalise_channels(foreground)
    background_prototypes = _normalise_channels(background_prototypes)
    logits = torch.cat(
        (
            _prototype_score(query_features, background_prototypes),
            _prototype_score(query_features, foreground),
        ),
        dim=1,
    )
    details: dict[str, int | str] = {
        "pooling_mode": pooling_mode,
        "pooling_window_size": kernel,
        "pooling_grid_height": int(pooled_features.shape[-2]),
        "pooling_grid_width": int(pooled_features.shape[-1]),
        "foreground_mode": foreground_mode,
        "local_foreground_prototypes": int(foreground_local.shape[0]),
        "foreground_prototypes": int(foreground.shape[0]),
        "background_prototypes": int(background_prototypes.shape[0]),
    }
    return logits, details


def connected_component_boxes(
    mask: np.ndarray,
    *,
    min_component_pixels: int = 1,
    keep_all: bool = True,
    probability: np.ndarray | None = None,
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Return 8-connected boxes; single mode follows official confidence CCA."""

    _, boxes, sizes = select_connected_components(
        mask,
        min_component_pixels=min_component_pixels,
        keep_all=keep_all,
        probability=probability,
    )
    return boxes, sizes


def select_connected_components(
    mask: np.ndarray,
    *,
    min_component_pixels: int = 1,
    keep_all: bool = True,
    probability: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[int]]:
    """Select all components or the official probability-mass CCA component."""

    binary = np.asarray(mask, dtype=bool)
    probability_array = None if probability is None else np.asarray(probability, dtype=np.float32)
    if probability_array is not None and probability_array.shape != binary.shape:
        raise ValueError("probability and mask shapes differ")
    height, width = binary.shape
    visited = np.zeros_like(binary, dtype=bool)
    components: list[dict[str, Any]] = []
    neighbours = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for start_y, start_x in zip(*np.nonzero(binary & ~visited)):
        if visited[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        count = 0
        xmin = xmax = int(start_x)
        ymin = ymax = int(start_y)
        pixels: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            count += 1
            pixels.append((y, x))
            xmin, xmax = min(xmin, x), max(xmax, x)
            ymin, ymax = min(ymin, y), max(ymax, y)
            for dy, dx in neighbours:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if count >= min_component_pixels:
            confidence = (
                float(sum(probability_array[y, x] for y, x in pixels))
                if probability_array is not None
                else float(count)
            )
            components.append(
                {
                    "count": count,
                    "box": (xmin, ymin, xmax, ymax),
                    "pixels": pixels,
                    "confidence": confidence,
                }
            )
    components.sort(key=lambda item: float(item["confidence"]), reverse=True)
    if not keep_all and components:
        components = components[:1]
    selected = np.zeros_like(binary)
    for component in components:
        for y, x in component["pixels"]:
            selected[y, x] = True
    return (
        selected,
        [component["box"] for component in components],
        [int(component["count"]) for component in components],
    )


@torch.inference_mode()
def refine_with_medsam(
    model: torch.nn.Module,
    image: np.ndarray,
    boxes: Iterable[tuple[int, int, int, int]],
    device: torch.device,
    *,
    input_size: int = 1024,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """Refine every automatic component box separately and union predictions."""

    height, width = image.shape[:2]
    boxes_list = list(boxes)
    if not boxes_list:
        empty = np.zeros((height, width), dtype=np.float32)
        return empty.astype(bool), empty, [], 0.0
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(input_size, input_size), mode="bilinear", align_corners=False).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    embedding = model.image_encoder(tensor)
    union_probability = torch.zeros((height, width), device=device)
    predicted_ious: list[float] = []
    for xmin, ymin, xmax, ymax in boxes_list:
        scaled = torch.tensor(
            [[[
                xmin / width * input_size,
                ymin / height * input_size,
                max(xmax, xmin + 1) / width * input_size,
                max(ymax, ymin + 1) / height * input_size,
            ]]],
            dtype=torch.float32,
            device=device,
        )
        sparse, dense = model.prompt_encoder(points=None, boxes=scaled, masks=None)
        low_res, iou_prediction = model.mask_decoder(
            image_embeddings=embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        probability = F.interpolate(
            torch.sigmoid(low_res),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        union_probability = torch.maximum(union_probability, probability)
        predicted_ious.append(float(iou_prediction.reshape(-1)[0].detach().cpu()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime = time.perf_counter() - started
    probability_np = union_probability.detach().cpu().numpy()
    return probability_np >= threshold, probability_np, predicted_ious, runtime


def _load_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _patient_metric(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        values[row["patient_id"]].append(float(row[key]))
    return {patient: float(np.mean(items)) for patient, items in sorted(values.items())}


def _metric_summary(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    patient_dice = _patient_metric(rows, "dice")
    patient_hd95 = _patient_metric(rows, "hd95")
    return {
        f"{prefix}_mean_dice": float(np.mean([row["dice"] for row in rows])),
        f"{prefix}_mean_iou": float(np.mean([row["iou"] for row in rows])),
        f"{prefix}_mean_hd95_pixels": float(np.mean([row["hd95"] for row in rows])),
        f"{prefix}_mean_precision": float(np.mean([row["precision"] for row in rows])),
        f"{prefix}_mean_recall": float(np.mean([row["recall"] for row in rows])),
        f"{prefix}_patient_mean_dice": float(np.mean(list(patient_dice.values()))),
        f"{prefix}_patient_dice": patient_dice,
        f"{prefix}_patient_mean_hd95_pixels": float(np.mean(list(patient_hd95.values()))),
        f"{prefix}_patient_hd95_pixels": patient_hd95,
    }


def _release_model(model: torch.nn.Module | None, device: torch.device) -> None:
    if model is not None:
        model.to("cpu")
        del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def prepare_new_output_directory(path: str | Path) -> Path:
    """Create an output directory while refusing to overwrite prior results."""

    destination = Path(path).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"output directory is not empty; choose a new directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _save_prediction_mask(
    destination: Path,
    stage: str,
    image_id: str,
    prediction: np.ndarray,
) -> None:
    """Save canonical ablation masks and the legacy ProtoMedSAM layout."""

    image = Image.fromarray(np.asarray(prediction, dtype=np.uint8) * 255)
    for output_path in (
        destination / "predictions" / stage / f"{image_id}.png",
        destination / f"{stage}_masks" / f"{image_id}.png",
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)


def run_protomed_sam_validation(
    *,
    manifest_path: str | Path,
    dataset_dir: str | Path,
    dinov2_source_dir: str | Path,
    protosam_source_dir: str | Path,
    dinov2_checkpoint: str | Path,
    medsam_checkpoint: str | Path,
    output_dir: str | Path,
    seed: int = 20261125,
    dinov2_input_size: int = 672,
    alp_pooling_mode: str = ALP_POOLING_LEGACY_GRID,
    prototype_grid_size: int = 8,
    alp_foreground_coverage_threshold: float = DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD,
    medsam_input_size: int = 1024,
    threshold: float = 0.5,
    keep_all_components: bool = True,
    min_component_pixels: int = 1,
    device_name: str = "cuda:0",
    max_queries: int | None = None,
    query_split: str = "validation_query",
) -> dict[str, Any]:
    """Run one-shot coarse and MedSAM-refined inference on a fixed query split."""

    alp_foreground_coverage_threshold = validate_alp_foreground_coverage_threshold(
        alp_foreground_coverage_threshold
    )
    if alp_pooling_mode not in ALP_POOLING_MODES:
        raise ValueError(f"alp_pooling_mode must be one of {ALP_POOLING_MODES}")
    records = _load_manifest(manifest_path)
    validate_manifest_patient_isolation(records)
    if query_split not in QUERY_SPLITS:
        raise ValueError(f"query_split must be one of {QUERY_SPLITS}")
    support = sample_support_records(records, shots=1, seed=seed)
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
    dataset_root = Path(dataset_dir).expanduser().resolve()
    destination = prepare_new_output_directory(output_dir)

    support_record = support[0]
    support_image = load_rgb(support_record["image_path"])
    support_mask_path = dataset_root / "masks" / "exudate" / f"{support_record['image_id']}.png"
    support_mask = load_binary_mask(support_mask_path)
    support_mask_tensor = torch.from_numpy(support_mask.astype(np.float32))[None, None]

    coarse_rows: list[dict[str, Any]] = []
    query_cache: list[dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    dino_model = load_dinov2_vitl14(dinov2_source_dir, dinov2_checkpoint, device)
    with torch.inference_mode():
        support_features = extract_dinov2_features(
            dino_model, image_to_dinov2_tensor(support_image, dinov2_input_size).to(device)
        )
        for record in query_records:
            image = load_rgb(record["image_path"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            query_features = extract_dinov2_features(
                dino_model, image_to_dinov2_tensor(image, dinov2_input_size).to(device)
            )
            feature_logits, prototype_details = prototype_logits(
                support_features,
                support_mask_tensor.to(device),
                query_features,
                pooling_mode=alp_pooling_mode,
                prototype_grid_size=prototype_grid_size,
                foreground_coverage_threshold=alp_foreground_coverage_threshold,
            )
            restored_logits = F.interpolate(
                feature_logits,
                size=image.shape[:2],
                mode="bilinear",
                align_corners=False,
            )
            probability = restored_logits.softmax(dim=1)[0, 1]
            raw_coarse_prediction = restored_logits.argmax(dim=1)[0].detach().cpu().numpy().astype(bool)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dino_runtime = time.perf_counter() - started
            probability_np = probability.detach().cpu().numpy()
            coarse_prediction, boxes, component_sizes = select_connected_components(
                raw_coarse_prediction,
                min_component_pixels=min_component_pixels,
                keep_all=keep_all_components,
                probability=probability_np,
            )
            coarse_rows.append(
                {
                    "image_id": record["image_id"],
                    "patient_id": record["patient_id"],
                    "dino_runtime_seconds": dino_runtime,
                    "component_count": len(boxes),
                    "coarse_empty": int(not coarse_prediction.any()),
                    "local_foreground_prototype_count": prototype_details[
                        "local_foreground_prototypes"
                    ],
                    "foreground_prototype_count": prototype_details[
                        "foreground_prototypes"
                    ],
                    "background_prototype_count": prototype_details[
                        "background_prototypes"
                    ],
                }
            )
            query_cache.append(
                {
                    "record": record,
                    "image": image,
                    "coarse_prediction": coarse_prediction,
                    "coarse_probability": probability_np,
                    "boxes": boxes,
                    "component_sizes": component_sizes,
                    "prototype_details": prototype_details,
                }
            )
            _save_prediction_mask(
                destination, "coarse", record["image_id"], coarse_prediction
            )
    dino_peak = float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else None
    _release_model(dino_model, device)
    dino_model = None

    refined_rows: list[dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    medsam_model = load_medsam_vit_b(protosam_source_dir, medsam_checkpoint, device)
    for item in query_cache:
        prediction, probability, predicted_ious, medsam_runtime = refine_with_medsam(
            medsam_model,
            item["image"],
            item["boxes"],
            device,
            input_size=medsam_input_size,
            threshold=threshold,
        )
        record = item["record"]
        refined_rows.append(
            {
                "image_id": record["image_id"],
                "patient_id": record["patient_id"],
                "medsam_runtime_seconds": medsam_runtime,
                "component_count": len(item["boxes"]),
                "coarse_empty": int(not item["coarse_prediction"].any()),
                "local_foreground_prototype_count": item["prototype_details"][
                    "local_foreground_prototypes"
                ],
                "medsam_predicted_iou_mean": float(np.mean(predicted_ious)) if predicted_ious else 0.0,
            }
        )
        item["refined_prediction"] = prediction
        _save_prediction_mask(destination, "refined", record["image_id"], prediction)
    medsam_peak = float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else None
    _release_model(medsam_model, device)
    medsam_model = None

    # Query truth is deliberately read only after both model stages have
    # completed. It cannot influence support selection, automatic prompts,
    # connected-component selection, or MedSAM decoding.
    for item, coarse_row, refined_row in zip(query_cache, coarse_rows, refined_rows):
        record = item["record"]
        target_path = dataset_root / "masks" / "exudate" / f"{record['image_id']}.png"
        target = load_binary_mask(target_path)
        coarse_row.update(binary_segmentation_metrics(item["coarse_prediction"], target))
        refined_row.update(binary_segmentation_metrics(item["refined_prediction"], target))

    coarse_patient_dice = _patient_metric(coarse_rows, "dice")
    refined_patient_dice = _patient_metric(refined_rows, "dice")
    combined_rows: list[dict[str, Any]] = []
    for coarse_row, refined_row in zip(coarse_rows, refined_rows):
        patient_id = str(coarse_row["patient_id"])
        combined_rows.append(
            {
                "threshold": alp_foreground_coverage_threshold,
                "alp_pooling_mode": prototype_details["pooling_mode"],
                "pooling_window_size": prototype_details["pooling_window_size"],
                "pooling_grid_height": prototype_details["pooling_grid_height"],
                "pooling_grid_width": prototype_details["pooling_grid_width"],
                "support_image_id": support_record["image_id"],
                "support_patient_id": support_record["patient_id"],
                "random_seed": seed,
                "query_image_id": coarse_row["image_id"],
                "query_patient_id": patient_id,
                "local_foreground_prototype_count": coarse_row[
                    "local_foreground_prototype_count"
                ],
                "foreground_prototype_count": coarse_row[
                    "foreground_prototype_count"
                ],
                "background_prototype_count": coarse_row[
                    "background_prototype_count"
                ],
                "coarse_dice": coarse_row["dice"],
                "coarse_patient_dice": coarse_patient_dice[patient_id],
                "coarse_iou": coarse_row["iou"],
                "coarse_precision": coarse_row["precision"],
                "coarse_lesion_recall": coarse_row["recall"],
                "coarse_hd95_pixels": coarse_row["hd95"],
                "refined_dice": refined_row["dice"],
                "refined_patient_dice": refined_patient_dice[patient_id],
                "refined_iou": refined_row["iou"],
                "refined_precision": refined_row["precision"],
                "refined_lesion_recall": refined_row["recall"],
                "refined_hd95_pixels": refined_row["hd95"],
            }
        )

    for name, rows in (("coarse_metrics.csv", coarse_rows), ("refined_metrics.csv", refined_rows)):
        with (destination / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (destination / "metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined_rows[0]))
        writer.writeheader()
        writer.writerows(combined_rows)

    result: dict[str, Any] = {
        "schema_version": 1,
        "model": "ProtoMedSAM",
        "inference_type": "training-free one-shot inference adapted from official ProtoSAM",
        "task": "Exudate",
        "task_status": "ProvisionalAliasMapping",
        "seed": seed,
        "query_split": query_split,
        "evaluation_population": f"positive {query_split} slices only",
        "shot_definition": "one support image-mask pair",
        "support_image_id": support_record["image_id"],
        "support_patient_id": support_record["patient_id"],
        "query_patient_count": len({row["patient_id"] for row in coarse_rows}),
        "query_image_count": len(coarse_rows),
        "query_ground_truth_usage": "metrics only after all predictions complete",
        "dinov2_input_size": dinov2_input_size,
        "alp_pooling_mode": prototype_details["pooling_mode"],
        "alp_pooling_window_size": prototype_details["pooling_window_size"],
        "alp_pooling_output_grid": [
            prototype_details["pooling_grid_height"],
            prototype_details["pooling_grid_width"],
        ],
        "legacy_prototype_grid_size_parameter": prototype_grid_size,
        "alp_foreground_coverage_threshold": alp_foreground_coverage_threshold,
        "alp_foreground_comparison_operator": ">",
        "alp_background_coverage_threshold": ALP_BACKGROUND_COVERAGE_THRESHOLD,
        "medsam_input_size": medsam_input_size,
        "keep_all_components": keep_all_components,
        "component_policy": "all" if keep_all_components else "official_confidence_cca",
        "min_component_pixels": min_component_pixels,
        "coarse_empty_count": sum(row["coarse_empty"] for row in coarse_rows),
        "mean_component_count": float(np.mean([row["component_count"] for row in coarse_rows])),
        "max_component_count": int(max(row["component_count"] for row in coarse_rows)),
        "mean_local_foreground_prototype_count": float(
            np.mean(
                [row["local_foreground_prototype_count"] for row in coarse_rows]
            )
        ),
        "query_image_ids": [row["image_id"] for row in coarse_rows],
        "prediction_layout": {
            "coarse": "predictions/coarse/<query_image_id>.png",
            "refined": "predictions/refined/<query_image_id>.png",
        },
        "dino_peak_gpu_memory_mib": dino_peak,
        "medsam_peak_gpu_memory_mib": medsam_peak,
        "dino_total_runtime_seconds": float(sum(row["dino_runtime_seconds"] for row in coarse_rows)),
        "medsam_total_runtime_seconds": float(sum(row["medsam_runtime_seconds"] for row in refined_rows)),
        "hd95_unit": "pixels (verified spatial spacing unavailable)",
        "hd95_surface": "four-connected inner boundary",
        "empty_mask_policy": "overlap: both-empty=1; HD95: both-empty=0 and exactly-one-empty=image diagonal penalty",
        **_metric_summary(coarse_rows, "coarse"),
        **_metric_summary(refined_rows, "refined"),
    }
    (destination / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
