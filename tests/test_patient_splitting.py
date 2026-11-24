"""Patient split tests use generic identifiers only, never real patient data."""

from __future__ import annotations

import unittest

from panfluid_sam.preprocessing import build_patient_split, validate_patient_split


class PatientSplittingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {"patient_key": f"case_{index:02d}", "image_count": 2, "annotation_count": 2, "paired_count": 2}
            for index in range(18)
        ]

    def test_split_is_reproducible_disjoint_and_nested(self) -> None:
        first = build_patient_split(
            self.records, seed=42, validation_patients=3, test_patients=3
        )
        second = build_patient_split(
            self.records, seed=42, validation_patients=3, test_patients=3
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first["train_patients"]), 12)
        self.assertEqual(len(first["validation_patients"]), 3)
        self.assertEqual(len(first["test_patients"]), 3)
        self.assertEqual(
            {name: len(value) for name, value in first["nested_train_subsets"].items()},
            {"1": 1, "3": 3, "5": 5, "10": 10, "all": 12},
        )
        validate_patient_split(first)

    def test_invalid_patient_overlap_is_rejected(self) -> None:
        split = build_patient_split(
            self.records, seed=42, validation_patients=3, test_patients=3
        )
        split["validation_patients"][0] = split["train_patients"][0]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_patient_split(split)


if __name__ == "__main__":
    unittest.main()
