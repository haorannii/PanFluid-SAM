from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from panfluid_sam.fewshot.protomed_sam import ALP_POOLING_LEGACY_GRID
from scripts.run_protomed_sam_one_shot import MULTI_RUN_SEEDS, build_parser, main


class ProtoMedSAMMultiRunTests(unittest.TestCase):
    @staticmethod
    def _required_arguments() -> list[str]:
        return [
            "--manifest",
            "manifest.csv",
            "--dataset-dir",
            "dataset",
            "--dinov2-source-dir",
            "dinov2",
            "--protosam-source-dir",
            "protosam",
            "--dinov2-checkpoint",
            "dino.pth",
            "--medsam-checkpoint",
            "medsam.pth",
            "--output-dir",
            "output",
        ]

    def test_cli_defaults_to_original_baseline_pooling(self) -> None:
        args = build_parser().parse_args(self._required_arguments())
        self.assertEqual(args.alp_foreground_coverage_threshold, 0.95)
        self.assertEqual(args.alp_pooling_mode, ALP_POOLING_LEGACY_GRID)

    def test_multi_run_dispatch_and_fixed_seeds_are_preserved(self) -> None:
        argv = [
            "run_protomed_sam_one_shot.py",
            *self._required_arguments(),
            "--multi-run",
        ]
        self.assertEqual(MULTI_RUN_SEEDS, tuple(range(20261125, 20261130)))
        with patch.object(sys, "argv", argv), patch(
            "scripts.run_protomed_sam_one_shot._run_multi",
            return_value=0,
        ) as mocked:
            self.assertEqual(main(), 0)
        args, _ = mocked.call_args.args
        self.assertTrue(args.multi_run)
        self.assertEqual(args.alp_pooling_mode, ALP_POOLING_LEGACY_GRID)


if __name__ == "__main__":
    unittest.main()
