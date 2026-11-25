"""Synthetic tests for private patient mapping helpers."""

from __future__ import annotations

import unittest

from panfluid_sam.preprocessing.dataset import verify_directory_mapping


class DatasetManifestTests(unittest.TestCase):
    def test_only_unique_normalized_identity_is_verified(self) -> None:
        statuses, pending = verify_directory_mapping(
            ["Patient A", "Patient-B", "Unmatched"],
            ["Patient Name", "patienta", "Patient B"],
        )
        self.assertEqual(statuses["Patient A"], "VerifiedExactNormalized")
        self.assertEqual(statuses["Patient-B"], "VerifiedExactNormalized")
        self.assertEqual(statuses["Unmatched"], "Pending")
        self.assertEqual(len(pending), 1)

    def test_ambiguous_review_rows_remain_pending(self) -> None:
        statuses, pending = verify_directory_mapping(["Case 1"], ["Case1", "Case 1"])
        self.assertEqual(statuses["Case 1"], "Pending")
        self.assertEqual(len(pending), 1)


if __name__ == "__main__":
    unittest.main()
