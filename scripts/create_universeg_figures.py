"""Create private validation figures from an existing UniverSeg experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _draw_curve(shots: list[int], slice_dice: list[float], patient_dice: list[float]) -> Image.Image:
    width, height = 960, 630
    left, right, top, bottom = 100, 40, 55, 85
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    plot_width = width - left - right
    plot_height = height - top - bottom
    draw.line((left, top, left, top + plot_height), fill="black", width=2)
    draw.line((left, top + plot_height, left + plot_width, top + plot_height), fill="black", width=2)
    for index in range(6):
        value = index / 5
        y = top + plot_height - int(value * plot_height)
        draw.line((left, y, left + plot_width, y), fill=(225, 225, 225), width=1)
        draw.text((35, y - 7), f"{value:.1f}", fill="black")
    minimum_shot, maximum_shot = min(shots), max(shots)

    def point(shot: int, value: float) -> tuple[int, int]:
        x = left + int((shot - minimum_shot) / (maximum_shot - minimum_shot) * plot_width)
        y = top + plot_height - int(value * plot_height)
        return x, y

    for shot in shots:
        x, _ = point(shot, 0)
        draw.text((x - 7, top + plot_height + 15), str(shot), fill="black")
    for values, colour in ((slice_dice, (35, 95, 180)), (patient_dice, (210, 75, 60))):
        points = [point(shot, value) for shot, value in zip(shots, values)]
        draw.line(points, fill=colour, width=4)
        for x, y in points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colour)
    draw.text((width // 2 - 110, 15), "UniverSeg validation performance", fill="black")
    draw.text((width // 2 - 65, height - 35), "Support images (shot)", fill="black")
    draw.text((10, 20), "Dice", fill="black")
    draw.rectangle((610, 70, 625, 85), fill=(35, 95, 180))
    draw.text((635, 70), "Slice-level mean Dice", fill="black")
    draw.rectangle((610, 95, 625, 110), fill=(210, 75, 60))
    draw.text((635, 95), "Patient-level mean Dice", fill="black")
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-shot", type=int, default=10)
    args = parser.parse_args()

    experiment_dir = args.experiment_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((experiment_dir / "summary.json").read_text(encoding="utf-8"))

    shots = [item["shots"] for item in summary["experiments"]]
    slice_dice = [item["mean_dice"] for item in summary["experiments"]]
    patient_dice = [item["patient_mean_dice"] for item in summary["experiments"]]
    _draw_curve(shots, slice_dice, patient_dice).save(output_dir / "universeg_shot_curve.png")

    manifest = {row["image_id"]: row for row in _read_csv(args.manifest.resolve())}
    metrics = _read_csv(experiment_dir / f"{args.case_shot}_shot_metrics.csv")
    by_patient: dict[str, list[dict[str, str]]] = {}
    for row in metrics:
        by_patient.setdefault(row["patient_id"], []).append(row)
    selected = [min(rows, key=lambda row: float(row["dice"])) for _, rows in sorted(by_patient.items())]

    rows: list[list[Image.Image]] = []
    for row_index, metric_row in enumerate(selected):
        image_id = metric_row["image_id"]
        record = manifest[image_id]
        with Image.open(record["image_path"]) as source:
            image = np.asarray(source.convert("L"))
        with Image.open(args.dataset_dir / "masks" / "exudate" / f"{image_id}.png") as source:
            truth = np.asarray(source.convert("L")) > 0
        with Image.open(experiment_dir / f"{args.case_shot}_shot" / f"{image_id}.png") as source:
            prediction = np.asarray(source.convert("L")) > 0
        overlay = np.stack([image, image, image], axis=-1).astype(np.float32)
        overlay[truth] = 0.55 * overlay[truth] + 0.45 * np.array([0, 255, 0])
        overlay[prediction] = 0.55 * overlay[prediction] + 0.45 * np.array([255, 0, 0])
        error = np.zeros((*truth.shape, 3), dtype=np.uint8)
        error[truth & prediction] = (255, 255, 255)
        error[truth & ~prediction] = (0, 0, 255)
        error[~truth & prediction] = (255, 0, 0)
        panels = [
            Image.fromarray(image).convert("RGB"),
            Image.fromarray(truth.astype(np.uint8) * 255).convert("RGB"),
            Image.fromarray(prediction.astype(np.uint8) * 255).convert("RGB"),
            Image.fromarray(overlay.astype(np.uint8)),
            Image.fromarray(error),
        ]
        rows.append(panels)

    panel_width, panel_height = rows[0][0].size
    header_height, label_height = 45, 35
    grid = Image.new(
        "RGB",
        (panel_width * 5, header_height + len(rows) * (panel_height + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    titles = ["CT", "Ground truth", "Prediction", "GT green / Pred red", "Error map"]
    for column, title in enumerate(titles):
        draw.text((column * panel_width + 8, 15), title, fill="black")
    for row_index, (metric_row, panels) in enumerate(zip(selected, rows)):
        y = header_height + row_index * (panel_height + label_height)
        for column, panel in enumerate(panels):
            grid.paste(panel, (column * panel_width, y))
        draw.text(
            (8, y + panel_height + 8),
            f"{metric_row['patient_id']} worst positive slice, Dice={float(metric_row['dice']):.3f}",
            fill="black",
        )
    grid.save(output_dir / f"universeg_{args.case_shot}shot_failure_cases.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
