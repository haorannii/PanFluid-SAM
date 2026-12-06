from __future__ import annotations

import unittest
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from panfluid_sam.fewshot.protomed_sam import (
    ALP_POOLING_LEGACY_GRID,
    ALP_POOLING_OFFICIAL_VALIDATION,
    DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD,
    connected_component_boxes,
    prepare_new_output_directory,
    prototype_logits,
    run_protomed_sam_validation,
    select_connected_components,
    validate_alp_foreground_coverage_threshold,
)


class ProtoMedSAMTests(unittest.TestCase):
    def test_connected_components_keep_all_or_largest(self) -> None:
        mask = np.zeros((8, 8), dtype=bool)
        mask[1:3, 1:3] = True
        mask[5:8, 4:8] = True
        boxes, sizes = connected_component_boxes(mask)
        self.assertEqual(boxes, [(4, 5, 7, 7), (1, 1, 2, 2)])
        self.assertEqual(sizes, [12, 4])
        largest, largest_sizes = connected_component_boxes(mask, keep_all=False)
        self.assertEqual(largest, [(4, 5, 7, 7)])
        self.assertEqual(largest_sizes, [12])

    def test_min_component_pixels_filters_small_regions(self) -> None:
        mask = np.zeros((5, 5), dtype=bool)
        mask[0, 0] = True
        mask[2:4, 2:4] = True
        boxes, sizes = connected_component_boxes(mask, min_component_pixels=2)
        self.assertEqual(boxes, [(2, 2, 3, 3)])
        self.assertEqual(sizes, [4])

    def test_single_component_uses_probability_mass_confidence(self) -> None:
        mask = np.zeros((6, 6), dtype=bool)
        mask[0:3, 0:3] = True
        mask[5, 5] = True
        probability = np.zeros((6, 6), dtype=np.float32)
        probability[0:3, 0:3] = 0.05
        probability[5, 5] = 0.99
        selected, boxes, sizes = select_connected_components(
            mask, keep_all=False, probability=probability
        )
        self.assertEqual(boxes, [(5, 5, 5, 5)])
        self.assertEqual(sizes, [1])
        self.assertEqual(int(selected.sum()), 1)

    def test_prototype_logits_are_finite_and_two_class(self) -> None:
        support = torch.randn(1, 16, 8, 8)
        query = support.clone()
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, :4, :4] = 1
        logits, details = prototype_logits(
            support,
            mask,
            query,
            prototype_grid_size=2,
            foreground_coverage_threshold=0.95,
        )
        self.assertEqual(tuple(logits.shape), (1, 2, 8, 8))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertGreaterEqual(int(details["foreground_prototypes"]), 1)
        self.assertGreaterEqual(int(details["background_prototypes"]), 1)

    def test_support_mask_changes_prototype_prediction(self) -> None:
        support = torch.zeros(1, 4, 8, 8)
        support[:, 0, :4, :] = 1
        support[:, 1, 4:, :] = 1
        query = support.clone()
        upper_mask = torch.zeros(1, 1, 8, 8)
        upper_mask[:, :, :4, :] = 1
        lower_mask = 1 - upper_mask
        upper_logits, _ = prototype_logits(
            support,
            upper_mask,
            query,
            prototype_grid_size=2,
            foreground_coverage_threshold=0.95,
        )
        lower_logits, _ = prototype_logits(
            support,
            lower_mask,
            query,
            prototype_grid_size=2,
            foreground_coverage_threshold=0.95,
        )
        self.assertFalse(torch.allclose(upper_logits, lower_logits))
        self.assertGreater(
            float(upper_logits[:, 1, :4].mean()),
            float(upper_logits[:, 1, 4:].mean()),
        )

    def test_foreground_threshold_controls_only_local_foreground_count(self) -> None:
        support = torch.randn(1, 8, 20, 20)
        query = support.clone()
        mask = torch.zeros(1, 1, 20, 20)
        coverages = (0.81, 0.91, 0.96, 0.50)
        for index, coverage in enumerate(coverages):
            row = index // 2
            column = index % 2
            count = round(coverage * 100)
            block = torch.zeros(10, 10)
            block.reshape(-1)[:count] = 1
            mask[
                0,
                0,
                row * 10 : (row + 1) * 10,
                column * 10 : (column + 1) * 10,
            ] = block
        expected_counts = {0.80: 3, 0.90: 2, 0.95: 1}
        background_counts = []
        for threshold, expected in expected_counts.items():
            _, details = prototype_logits(
                support,
                mask,
                query,
                pooling_mode=ALP_POOLING_LEGACY_GRID,
                prototype_grid_size=2,
                foreground_coverage_threshold=threshold,
            )
            self.assertEqual(details["local_foreground_prototypes"], expected)
            background_counts.append(details["background_prototypes"])
        self.assertEqual(len(set(background_counts)), 1)

    def test_official_validation_pooling_uses_two_by_two_window(self) -> None:
        support = torch.randn(1, 8, 48, 48)
        query = support.clone()
        mask = torch.zeros(1, 1, 48, 48)
        for row, column in ((4, 5), (9, 11), (15, 2), (20, 19)):
            mask[:, :, row * 2 : row * 2 + 2, column * 2 : column * 2 + 2] = 1
        _, details = prototype_logits(
            support,
            mask,
            query,
            pooling_mode=ALP_POOLING_OFFICIAL_VALIDATION,
        )
        self.assertEqual(details["pooling_mode"], ALP_POOLING_OFFICIAL_VALIDATION)
        self.assertEqual(details["pooling_window_size"], 2)
        self.assertEqual(details["pooling_grid_height"], 24)
        self.assertEqual(details["pooling_grid_width"], 24)
        self.assertEqual(details["local_foreground_prototypes"], 4)
        self.assertEqual(details["foreground_prototypes"], 5)
        self.assertEqual(details["background_prototypes"], 572)

    def test_strict_threshold_fallback_and_local_prototypes_change_matching(self) -> None:
        support = torch.zeros(1, 4, 8, 8)
        support[:, 0, :4, :4] = 1
        support[:, 1, :4, 4:] = 1
        support[:, 2, 4:, :] = 1
        query = support.clone()
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, :4, :] = 1
        local_logits, local_details = prototype_logits(
            support,
            mask,
            query,
            pooling_mode=ALP_POOLING_OFFICIAL_VALIDATION,
            foreground_coverage_threshold=0.95,
        )
        fallback_logits, fallback_details = prototype_logits(
            support,
            mask,
            query,
            pooling_mode=ALP_POOLING_OFFICIAL_VALIDATION,
            foreground_coverage_threshold=1.0,
        )
        self.assertEqual(local_details["foreground_mode"], "gridconv+")
        self.assertEqual(local_details["local_foreground_prototypes"], 8)
        self.assertEqual(fallback_details["foreground_mode"], "mask")
        self.assertEqual(fallback_details["local_foreground_prototypes"], 0)
        self.assertEqual(fallback_details["foreground_prototypes"], 1)
        self.assertFalse(torch.allclose(local_logits, fallback_logits))

    def test_default_legacy_grid_preserves_six_by_six_window(self) -> None:
        support = torch.randn(1, 4, 48, 48)
        query = support.clone()
        mask = torch.zeros(1, 1, 48, 48)
        mask[:, :, :6, :6] = 1
        _, details = prototype_logits(
            support,
            mask,
            query,
            prototype_grid_size=8,
        )
        self.assertEqual(details["pooling_mode"], ALP_POOLING_LEGACY_GRID)
        self.assertEqual(details["pooling_window_size"], 6)
        self.assertEqual(details["pooling_grid_height"], 8)
        self.assertEqual(details["pooling_grid_width"], 8)
        self.assertEqual(details["local_foreground_prototypes"], 1)

    def test_public_api_pooling_defaults_are_legacy_grid(self) -> None:
        self.assertEqual(
            signature(prototype_logits).parameters["pooling_mode"].default,
            ALP_POOLING_LEGACY_GRID,
        )
        self.assertEqual(
            signature(run_protomed_sam_validation)
            .parameters["alp_pooling_mode"]
            .default,
            ALP_POOLING_LEGACY_GRID,
        )

    def test_default_threshold_matches_explicit_original_baseline(self) -> None:
        self.assertEqual(DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD, 0.95)
        support = torch.randn(1, 4, 8, 8)
        query = torch.randn(1, 4, 8, 8)
        mask = torch.zeros(1, 1, 8, 8)
        mask[:, :, :4, :4] = 1
        default_logits, default_details = prototype_logits(
            support, mask, query, prototype_grid_size=2
        )
        explicit_logits, explicit_details = prototype_logits(
            support,
            mask,
            query,
            prototype_grid_size=2,
            foreground_coverage_threshold=0.95,
        )
        self.assertTrue(torch.equal(default_logits, explicit_logits))
        self.assertEqual(default_details, explicit_details)

    def test_invalid_foreground_thresholds_are_rejected(self) -> None:
        for value in (0.0, -0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, r"interval \(0, 1\]"):
                    validate_alp_foreground_coverage_threshold(value)

    def test_nonempty_output_directory_is_not_overwritten(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "result"
            created = prepare_new_output_directory(output)
            self.assertEqual(created, output.resolve())
            (output / "existing.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                prepare_new_output_directory(output)


if __name__ == "__main__":
    unittest.main()
