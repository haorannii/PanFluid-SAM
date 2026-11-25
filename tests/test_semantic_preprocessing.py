"""Synthetic tests for explicit semantic LabelMe mappings."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from panfluid_sam.preprocessing import SemanticClass, SemanticPolicy, load_semantic_policy
from panfluid_sam.preprocessing.semantics import rasterize_semantic_masks


class SemanticPreprocessingTests(unittest.TestCase):
    def test_independent_masks_union_only_declared_aliases(self) -> None:
        policy = SemanticPolicy(
            classes=(
                SemanticClass("pancreas", ("pancreas", "pancreas_alias"), "Confirmed"),
                SemanticClass("exudate", ("exudate",), "Provisional"),
            )
        )
        annotation = {
            "shapes": [
                {"label": "pancreas_alias", "shape_type": "rectangle", "points": [[1, 1], [4, 4]]},
                {"label": "exudate", "shape_type": "rectangle", "points": [[6, 6], [8, 8]]},
                {"label": "unresolved", "shape_type": "rectangle", "points": [[10, 10], [12, 12]]},
            ]
        }
        masks, unmapped = rasterize_semantic_masks(annotation, (16, 16), policy)
        self.assertNotEqual(masks["pancreas"].getbbox(), None)
        self.assertNotEqual(masks["exudate"].getbbox(), None)
        self.assertEqual(masks["pancreas"].getpixel((7, 7)), 0)
        self.assertEqual(unmapped, {"unresolved": 1})

    def test_duplicate_alias_is_rejected(self) -> None:
        policy = SemanticPolicy(
            classes=(
                SemanticClass("a", ("same",), "Confirmed"),
                SemanticClass("b", ("same",), "Confirmed"),
            )
        )
        with self.assertRaisesRegex(ValueError, "more than one class"):
            _ = policy.alias_to_class

    def test_yaml_policy_loader_is_path_portable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "semantics.yaml"
            path.write_text(
                "semantic_classes:\n  target:\n    status: Confirmed\n    aliases: [a, b]\n",
                encoding="utf-8",
            )
            policy = load_semantic_policy(path)
            self.assertEqual(policy.alias_to_class, {"a": "target", "b": "target"})


if __name__ == "__main__":
    unittest.main()
