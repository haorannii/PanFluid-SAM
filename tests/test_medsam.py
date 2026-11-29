"""Tests for the explicitly labelled MedSAM oracle-prompt control."""

from __future__ import annotations

import unittest

import numpy as np

from panfluid_sam.fewshot.medsam import tight_mask_box


class MedSAMControlTests(unittest.TestCase):
    def test_tight_mask_box_encloses_all_components(self) -> None:
        mask = np.zeros((8, 9), dtype=np.uint8)
        mask[1:3, 2:4] = 1
        mask[6, 8] = 1
        self.assertEqual(tight_mask_box(mask), (2, 1, 8, 6))

    def test_empty_mask_has_no_box(self) -> None:
        self.assertIsNone(tight_mask_box(np.zeros((3, 4), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
