"""Tests for segmentation metrics and explicit empty-mask behaviour."""

from __future__ import annotations

import unittest

import numpy as np

from panfluid_sam.evaluation import binary_segmentation_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_perfect_nonempty_mask(self) -> None:
        target = np.array([[0, 1], [0, 1]])
        self.assertEqual(
            binary_segmentation_metrics(target, target),
            {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0},
        )

    def test_known_partial_overlap(self) -> None:
        target = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])
        metrics = binary_segmentation_metrics(prediction, target)
        self.assertAlmostEqual(metrics["dice"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)

    def test_both_empty_is_perfect(self) -> None:
        empty = np.zeros((2, 2), dtype=np.uint8)
        self.assertEqual(binary_segmentation_metrics(empty, empty)["dice"], 1.0)

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            binary_segmentation_metrics(np.zeros((2, 2)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
