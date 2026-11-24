"""Convert LabelMe JSON annotations to class masks and visual overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panfluid_sam.preprocessing import convert_labelme_dataset, load_preprocessing_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="Optional JSON conversion report path")
    args = parser.parse_args()

    report = convert_labelme_dataset(load_preprocessing_config(args.config))
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
