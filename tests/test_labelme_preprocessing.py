"""Tests use generic synthetic shapes only; they are not patient data or experiment results."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from panfluid_sam.preprocessing import PreprocessingConfig, audit_labelme_dataset, convert_labelme_dataset
from panfluid_sam.preprocessing.labelme import rasterize_annotation


class LabelMePreprocessingTests(unittest.TestCase):
    def test_rasterizes_multiple_supported_shapes(self) -> None:
        annotation = {
            "shapes": [
                {"label": "target", "shape_type": "polygon", "points": [[1, 1], [6, 1], [6, 6]]},
                {"label": "target", "shape_type": "rectangle", "points": [[8, 8], [12, 12]]},
                {"label": "target", "shape_type": "circle", "points": [[12, 4], [14, 4]]},
            ]
        }
        mask, skipped = rasterize_annotation(annotation, (16, 16), {"target": 3})
        self.assertEqual(mask.getpixel((4, 2)), 3)
        self.assertEqual(mask.getpixel((9, 9)), 3)
        self.assertEqual(mask.getpixel((12, 4)), 3)
        self.assertEqual(skipped, [])

    def test_unknown_label_requires_explicit_policy(self) -> None:
        annotation = {
            "shapes": [
                {"label": "unknown", "shape_type": "rectangle", "points": [[1, 1], [2, 2]]}
            ]
        }
        with self.assertRaisesRegex(ValueError, "unknown label"):
            rasterize_annotation(annotation, (4, 4), {"target": 1})
        mask, skipped = rasterize_annotation(annotation, (4, 4), {"target": 1}, "skip")
        self.assertEqual(skipped, ["unknown"])
        self.assertEqual(mask.getbbox(), None)

    def test_audit_and_convert_preserve_nested_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            input_dir = root / "input" / "case_a"
            output_dir = root / "output"
            input_dir.mkdir(parents=True)
            Image.new("L", (16, 16), 100).save(input_dir / "slice_001.bmp")
            annotation = {
                "imageWidth": 16,
                "imageHeight": 16,
                "shapes": [
                    {
                        "label": "target",
                        "shape_type": "polygon",
                        "points": [[2, 2], [10, 2], [10, 10], [2, 10]],
                    }
                ],
            }
            (input_dir / "slice_001.json").write_text(json.dumps(annotation), encoding="utf-8")
            Image.new("L", (4, 4), 0).save(input_dir / "unpaired.bmp")

            config = PreprocessingConfig(
                input_dir=root / "input", output_dir=output_dir, labels={"target": 1}
            )
            audit = audit_labelme_dataset(config)
            self.assertEqual(audit["paired_count"], 1)
            self.assertEqual(audit["images_without_json"], ["case_a/unpaired"])
            self.assertEqual(audit["label_shape_counts"], {"target": 1})

            conversion = convert_labelme_dataset(config)
            self.assertEqual(conversion["converted_count"], 1)
            self.assertTrue((output_dir / "masks" / "case_a" / "slice_001.png").is_file())
            self.assertTrue((output_dir / "overlays" / "case_a" / "slice_001.png").is_file())


if __name__ == "__main__":
    unittest.main()
