"""Tests for rejecting incomplete ProtoSAM checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from panfluid_sam.fewshot.protosam_assets import REQUIRED_SOURCE_FILES, validate_protosam_assets


class ProtoSAMAssetTests(unittest.TestCase):
    def test_partial_checkpoints_are_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source"
            for relative in REQUIRED_SOURCE_FILES:
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("placeholder", encoding="utf-8")
            dino = root / "dino.pth"
            medsam = root / "medsam.pth"
            dino.write_bytes(b"partial")
            medsam.write_bytes(b"partial")
            result = validate_protosam_assets(source, dino, medsam)
            self.assertTrue(result["source_complete"])
            self.assertFalse(result["dino_vitl14"]["complete"])
            self.assertFalse(result["medsam_vit_b"]["complete"])
            self.assertFalse(result["ready_for_runtime_smoke_test"])


if __name__ == "__main__":
    unittest.main()
