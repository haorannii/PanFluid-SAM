"""Create private ProtoMedSAM failure-case panels without exposing identifiers."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _normalised_grayscale(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32)
    minimum, maximum = float(array.min()), float(array.max())
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum) * 255
    else:
        array = np.zeros_like(array)
    return Image.fromarray(array.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR).convert("RGB")


def _mask(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((size, size), Image.Resampling.NEAREST)) > 0


def _overlay(base: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    array = np.asarray(base, dtype=np.float32).copy()
    array[mask] = array[mask] * 0.35 + np.asarray(color, dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _error_map(target: np.ndarray, prediction: np.ndarray) -> Image.Image:
    image = np.zeros((*target.shape, 3), dtype=np.uint8)
    image[target & prediction] = (60, 190, 90)
    image[~target & prediction] = (230, 90, 70)
    image[target & ~prediction] = (70, 120, 235)
    return Image.fromarray(image)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=5)
    args = parser.parse_args()

    manifest = {row["image_id"]: row for row in _read_csv(args.manifest)}
    coarse_rows = _read_csv(args.results_dir / "coarse_metrics.csv")
    refined_rows = _read_csv(args.results_dir / "refined_metrics.csv")
    candidates = []
    for coarse, refined in zip(coarse_rows, refined_rows):
        candidates.append(
            {
                "image_id": coarse["image_id"],
                "coarse": float(coarse["dice"]),
                "refined": float(refined["dice"]),
                "delta": float(refined["dice"]) - float(coarse["dice"]),
            }
        )
    refined_values = sorted(float(item["refined"]) for item in candidates)
    median_refined = refined_values[len(refined_values) // 2]
    ranked = (
        sorted(candidates, key=lambda row: float(row["refined"]))[:1]
        + sorted(candidates, key=lambda row: float(row["delta"]))[:1]
        + sorted(candidates, key=lambda row: float(row["refined"]), reverse=True)[:1]
        + sorted(candidates, key=lambda row: float(row["delta"]), reverse=True)[:1]
        + sorted(candidates, key=lambda row: abs(float(row["refined"]) - median_refined))[:1]
        + sorted(candidates, key=lambda row: float(row["refined"]))
    )
    chosen: list[dict[str, float | str]] = []
    for item in ranked:
        if item["image_id"] not in {row["image_id"] for row in chosen}:
            chosen.append(item)
        if len(chosen) == args.cases:
            break

    panel_size = 256
    label_height = 42
    column_titles = ("CT", "Ground truth", "Coarse", "MedSAM refined", "Refined error")
    canvas = Image.new("RGB", (panel_size * len(column_titles), label_height + (panel_size + label_height) * len(chosen)), "white")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(column_titles):
        draw.text((column * panel_size + 8, 14), title, fill="black")

    for row_index, item in enumerate(chosen):
        image_id = str(item["image_id"])
        record = manifest[image_id]
        base = _normalised_grayscale(Path(record["image_path"]), panel_size)
        target = _mask(args.dataset_dir / "masks" / "exudate" / f"{image_id}.png", panel_size)
        coarse = _mask(args.results_dir / "coarse_masks" / f"{image_id}.png", panel_size)
        refined = _mask(args.results_dir / "refined_masks" / f"{image_id}.png", panel_size)
        panels = (
            base,
            _overlay(base, target, (50, 210, 80)),
            _overlay(base, coarse, (245, 150, 35)),
            _overlay(base, refined, (35, 205, 235)),
            _error_map(target, refined),
        )
        top = label_height + row_index * (panel_size + label_height)
        for column, panel in enumerate(panels):
            canvas.paste(panel, (column * panel_size, top))
        caption = f"Case {row_index + 1}   coarse Dice={float(item['coarse']):.3f}   refined Dice={float(item['refined']):.3f}   delta={float(item['delta']):+.3f}"
        draw.text((8, top + panel_size + 12), caption, fill="black")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output_dir / "protomed_sam_representative_cases.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
