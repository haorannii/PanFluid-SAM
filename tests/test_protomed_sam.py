from __future__ import annotations

import unittest

import numpy as np
import torch

from panfluid_sam.fewshot.protomed_sam import (
    connected_component_boxes,
    prototype_logits,
    select_connected_components,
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
            support, mask, query, prototype_grid_size=2, threshold=0.95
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
            support, upper_mask, query, prototype_grid_size=2, threshold=0.95
        )
        lower_logits, _ = prototype_logits(
            support, lower_mask, query, prototype_grid_size=2, threshold=0.95
        )
        self.assertFalse(torch.allclose(upper_logits, lower_logits))
        self.assertGreater(
            float(upper_logits[:, 1, :4].mean()),
            float(upper_logits[:, 1, 4:].mean()),
        )


if __name__ == "__main__":
    unittest.main()
