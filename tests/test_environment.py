from __future__ import annotations

import unittest
from pathlib import Path

from panfluid_sam.utils.environment import collect_environment


class EnvironmentReportTest(unittest.TestCase):
    def test_report_contains_reproducibility_fields(self) -> None:
        report = collect_environment(Path.cwd())

        self.assertIn("python", report)
        self.assertIn("platform", report)
        self.assertIn("workspace_disk", report)
        self.assertIn("git", report)
        self.assertIn("nvidia_smi", report)
        self.assertIn("torch", report)
        self.assertRegex(report["python"]["version"], r"^\d+\.\d+\.\d+$")
        self.assertGreater(report["workspace_disk"]["free_gib"], 0)


if __name__ == "__main__":
    unittest.main()
