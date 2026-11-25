"""Binary segmentation metrics with explicit empty-mask behaviour."""

from __future__ import annotations

from typing import Any

import numpy as np


def binary_segmentation_metrics(prediction: Any, target: Any) -> dict[str, float]:
    """Return Dice, IoU, precision and recall for binary arrays.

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
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0}
    dice = 2.0 * true_positive / (2 * true_positive + false_positive + false_negative)
    iou = true_positive / union if union else 1.0
    precision = true_positive / pred_pixels if pred_pixels else 1.0
    recall = true_positive / target_pixels if target_pixels else 1.0
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }
