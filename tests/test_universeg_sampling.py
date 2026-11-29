"""Tests for leakage-safe nested support sampling."""

from __future__ import annotations

import unittest

from panfluid_sam.fewshot.universeg import (
    sample_support_records,
    validate_manifest_patient_isolation,
)


class UniverSegSamplingTests(unittest.TestCase):
    def test_larger_shot_sets_extend_one_fixed_order(self) -> None:
        records = [
            {
                "patient_id": f"P{patient:03d}",
                "image_id": f"P{patient:03d}/slice_{image}",
                "dataset_split": "support_pool",
                "exudate_present": "True",
            }
            for patient in range(1, 7)
            for image in range(2)
        ]
        three = sample_support_records(records, shots=3, seed=17)
        five = sample_support_records(records, shots=5, seed=17)
        self.assertEqual(
            [item["image_id"] for item in three],
            [item["image_id"] for item in five[:3]],
        )
        self.assertEqual(len({item["patient_id"] for item in five}), 5)

    def test_non_support_and_nonpositive_records_are_excluded(self) -> None:
        records = [
            {
                "patient_id": "P001",
                "image_id": "valid",
                "dataset_split": "support_pool",
                "exudate_present": "True",
            },
            {
                "patient_id": "P002",
                "image_id": "query",
                "dataset_split": "validation_query",
                "exudate_present": "True",
            },
            {
                "patient_id": "P003",
                "image_id": "unknown",
                "dataset_split": "support_pool",
                "exudate_present": "False",
            },
        ]
        selected = sample_support_records(records, shots=1, seed=17)
        self.assertEqual(selected[0]["image_id"], "valid")

    def test_patient_leakage_is_rejected(self) -> None:
        records = [
            {"patient_id": "P001", "image_id": "support", "dataset_split": "support_pool"},
            {"patient_id": "P001", "image_id": "query", "dataset_split": "test_query"},
        ]
        with self.assertRaisesRegex(ValueError, "patients assigned"):
            validate_manifest_patient_isolation(records)

    def test_disjoint_patient_manifest_is_accepted(self) -> None:
        records = [
            {"patient_id": "P001", "image_id": "support", "dataset_split": "support_pool"},
            {"patient_id": "P002", "image_id": "query", "dataset_split": "test_query"},
        ]
        validate_manifest_patient_isolation(records)


if __name__ == "__main__":
    unittest.main()
