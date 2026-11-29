"""Binary segmentation metrics with explicit empty-mask behaviour."""

from __future__ import annotations

from typing import Any

import numpy as np


def _surface(mask: np.ndarray) -> np.ndarray:
    """Return the four-connected inner boundary of a 2D binary mask."""

    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        mask
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & ~interior


def _squared_edt_1d(values: np.ndarray, spacing: float) -> np.ndarray:
    """Exact one-dimensional squared Euclidean distance transform."""

    finite = np.flatnonzero(np.isfinite(values))
    if not finite.size:
        return np.full(values.shape, np.inf, dtype=np.float64)
    coordinates = np.arange(values.size, dtype=np.float64) * spacing
    sites = np.empty(finite.size, dtype=np.int64)
    boundaries = np.empty(finite.size + 1, dtype=np.float64)
    envelope_index = 0
    sites[0] = finite[0]
    boundaries[0] = -np.inf
    boundaries[1] = np.inf
    for site in finite[1:]:
        site_coordinate = coordinates[site]
        while True:
            previous = sites[envelope_index]
            previous_coordinate = coordinates[previous]
            intersection = (
                (values[site] + site_coordinate**2)
                - (values[previous] + previous_coordinate**2)
            ) / (2.0 * (site_coordinate - previous_coordinate))
            if intersection > boundaries[envelope_index]:
                break
            envelope_index -= 1
        envelope_index += 1
        sites[envelope_index] = site
        boundaries[envelope_index] = intersection
        boundaries[envelope_index + 1] = np.inf

    result = np.empty(values.shape, dtype=np.float64)
    envelope_index = 0
    for index, coordinate in enumerate(coordinates):
        while boundaries[envelope_index + 1] < coordinate:
            envelope_index += 1
        site = sites[envelope_index]
        result[index] = (coordinate - coordinates[site]) ** 2 + values[site]
    return result


def _distance_to_surface(surface: np.ndarray, spacing: tuple[float, float]) -> np.ndarray:
    """Return exact Euclidean distance to the nearest true surface pixel."""

    initial = np.where(surface, 0.0, np.inf)
    column_pass = np.empty(initial.shape, dtype=np.float64)
    for column in range(initial.shape[1]):
        column_pass[:, column] = _squared_edt_1d(initial[:, column], spacing[0])
    squared = np.empty(initial.shape, dtype=np.float64)
    for row in range(initial.shape[0]):
        squared[row] = _squared_edt_1d(column_pass[row], spacing[1])
    return np.sqrt(squared)


def hd95_distance(
    prediction: Any,
    target: Any,
    *,
    spacing: tuple[float, float] = (1.0, 1.0),
) -> float:
    """Return symmetric 95th-percentile Hausdorff distance for 2D masks.

    Surfaces use a four-connected inner boundary. When both masks are empty the
    distance is zero. When exactly one mask is empty, the in-plane image
    diagonal is returned as a finite worst-case penalty. With the default
    spacing the unit is pixels; millimetres are valid only when verified pixel
    spacing is supplied.
    """

    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"prediction and target shapes differ: {pred.shape} != {truth.shape}")
    if pred.ndim != 2:
        raise ValueError(f"HD95 expects 2D masks, got {pred.ndim} dimensions")
    if len(spacing) != 2 or any(float(value) <= 0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    pred_nonempty = bool(pred.any())
    truth_nonempty = bool(truth.any())
    if not pred_nonempty and not truth_nonempty:
        return 0.0
    if pred_nonempty != truth_nonempty:
        return float(
            np.hypot((pred.shape[0] - 1) * spacing[0], (pred.shape[1] - 1) * spacing[1])
        )

    pred_surface = _surface(pred)
    truth_surface = _surface(truth)
    distance_to_truth = _distance_to_surface(truth_surface, spacing)
    distance_to_prediction = _distance_to_surface(pred_surface, spacing)
    symmetric_distances = np.concatenate(
        (distance_to_truth[pred_surface], distance_to_prediction[truth_surface])
    )
    return float(np.percentile(symmetric_distances, 95))


def binary_segmentation_metrics(
    prediction: Any,
    target: Any,
    *,
    spacing: tuple[float, float] = (1.0, 1.0),
) -> dict[str, float]:
    """Return Dice, IoU, HD95, precision and recall for binary arrays.

    Empty-mask policy:
    - both masks empty: all metrics are 1;
    - empty target with a non-empty prediction: Dice/IoU/precision are 0 and
      recall is 1 because there are no missed target pixels;
    - non-empty target with an empty prediction: Dice/IoU/recall are 0 and
      precision is 1 because no false-positive pixel was produced.
    """

    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"prediction and target shapes differ: {pred.shape} != {truth.shape}")

    true_positive = int(np.count_nonzero(pred & truth))
    false_positive = int(np.count_nonzero(pred & ~truth))
    false_negative = int(np.count_nonzero(~pred & truth))
    pred_pixels = true_positive + false_positive
    target_pixels = true_positive + false_negative
    union = true_positive + false_positive + false_negative

    if pred_pixels == 0 and target_pixels == 0:
        return {"dice": 1.0, "iou": 1.0, "hd95": 0.0, "precision": 1.0, "recall": 1.0}
    dice = 2.0 * true_positive / (2 * true_positive + false_positive + false_negative)
    iou = true_positive / union if union else 1.0
    precision = true_positive / pred_pixels if pred_pixels else 1.0
    recall = true_positive / target_pixels if target_pixels else 1.0
    return {
        "dice": float(dice),
        "iou": float(iou),
        "hd95": hd95_distance(pred, truth, spacing=spacing),
        "precision": float(precision),
        "recall": float(recall),
    }
