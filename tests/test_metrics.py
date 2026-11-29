"""Tests for segmentation metrics and explicit empty-mask behaviour."""

from __future__ import annotations

import unittest

import numpy as np

from panfluid_sam.evaluation import binary_segmentation_metrics, hd95_distance


class BinaryMetricsTests(unittest.TestCase):
    def test_perfect_nonempty_mask(self) -> None:
        target = np.array([[0, 1], [0, 1]])
        self.assertEqual(
            binary_segmentation_metrics(target, target),
            {"dice": 1.0, "iou": 1.0, "hd95": 0.0, "precision": 1.0, "recall": 1.0},
        )

    def test_known_partial_overlap(self) -> None:
        target = np.array([[1, 1], [0, 0]])
        prediction = np.array([[1, 0], [1, 0]])
        metrics = binary_segmentation_metrics(prediction, target)
        self.assertAlmostEqual(metrics["dice"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)

    def test_hd95_for_shifted_single_pixels(self) -> None:
        target = np.zeros((5, 5), dtype=np.uint8)
        prediction = np.zeros((5, 5), dtype=np.uint8)
        target[1, 1] = 1
        prediction[4, 5 - 1] = 1
        self.assertAlmostEqual(hd95_distance(prediction, target), np.hypot(3, 3))

    def test_hd95_empty_policy_and_spacing(self) -> None:
        empty = np.zeros((3, 4), dtype=np.uint8)
        nonempty = empty.copy()
        nonempty[1, 1] = 1
        self.assertEqual(hd95_distance(empty, empty), 0.0)
        self.assertAlmostEqual(hd95_distance(nonempty, empty, spacing=(2.0, 3.0)), np.hypot(4, 9))

    def test_hd95_matches_brute_force_surface_distances(self) -> None:
        target = np.zeros((7, 8), dtype=np.uint8)
        prediction = np.zeros((7, 8), dtype=np.uint8)
        target[1:4, 1:5] = 1
        prediction[2:6, 3:7] = 1

        def surface(mask: np.ndarray) -> np.ndarray:
            padded = np.pad(mask.astype(bool), 1)
            interior = (
                mask.astype(bool)
                & padded[:-2, 1:-1]
                & padded[2:, 1:-1]
                & padded[1:-1, :-2]
                & padded[1:-1, 2:]
            )
            return mask.astype(bool) & ~interior

        target_points = np.argwhere(surface(target))
        prediction_points = np.argwhere(surface(prediction))
        directed = []
        for source, destination in (
            (prediction_points, target_points),
            (target_points, prediction_points),
        ):
            for point in source:
                directed.append(float(np.sqrt(((destination - point) ** 2).sum(axis=1)).min()))
        self.assertAlmostEqual(hd95_distance(prediction, target), np.percentile(directed, 95))

    def test_both_empty_is_perfect(self) -> None:
        empty = np.zeros((2, 2), dtype=np.uint8)
        self.assertEqual(binary_segmentation_metrics(empty, empty)["dice"], 1.0)

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            binary_segmentation_metrics(np.zeros((2, 2)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
