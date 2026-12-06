"""Run private one-shot ProtoMedSAM inference without query-GT prompts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from panfluid_sam.fewshot.protomed_sam import (
    ALP_POOLING_MODES,
    ALP_POOLING_LEGACY_GRID,
    DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD,
    run_protomed_sam_validation,
    validate_alp_foreground_coverage_threshold,
)
from panfluid_sam.fewshot.universeg import sample_support_records


MULTI_RUN_SEEDS = (20261125, 20261126, 20261127, 20261128, 20261129)
MULTI_RUN_FIELDS = (
    "run_id",
    "seed",
    "support_image_id",
    "support_patient_id",
    "support_image_path",
    "support_mask_path",
    "validation_ct_count",
    "mean_dice",
    "patient_mean_dice",
    "patient_dice",
    "status",
    "error",
    "output_dir",
)


class ExperimentIntegrityError(RuntimeError):
    """Raised when fixed multi-run data or configuration changes."""


class MultiRunCsvConflictError(RuntimeError):
    """Raised when append-only CSV rows cannot be resolved unambiguously."""


def _alp_threshold_arg(value: str) -> float:
    try:
        return validate_alp_foreground_coverage_threshold(float(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--dinov2-source-dir", type=Path, required=True)
    parser.add_argument("--protosam-source-dir", type=Path, required=True)
    parser.add_argument("--dinov2-checkpoint", type=Path, required=True)
    parser.add_argument("--medsam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument(
        "--multi-run",
        action="store_true",
        help=(
            "Run five complete validation rounds with the fixed seeds "
            "20261125-20261129. In this mode --output-dir is the multi-run root."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-component-pixels", type=int, default=1)
    parser.add_argument("--single-component", action="store_true")
    parser.add_argument(
        "--alp-pooling-mode",
        choices=ALP_POOLING_MODES,
        default=ALP_POOLING_LEGACY_GRID,
        help=(
            "Support prototype pooling: legacy_grid is the historical "
            "6x6-window/8x8-grid baseline (default); official_validation "
            "uses pinned ProtoSAM val_wsize=2"
        ),
    )
    parser.add_argument(
        "--alp-foreground-coverage-threshold",
        type=_alp_threshold_arg,
        default=DEFAULT_ALP_FOREGROUND_COVERAGE_THRESHOLD,
        help=(
            "ALP local foreground prototype coverage threshold in (0, 1]; "
            "default: 0.95"
        ),
    )
    parser.add_argument("--max-queries", type=int)
    parser.add_argument(
        "--query-split",
        choices=("validation_query", "test_query"),
        default="validation_query",
    )
    return parser


def _run_validation(args: argparse.Namespace, *, seed: int, output_dir: Path) -> dict[str, Any]:
    return run_protomed_sam_validation(
        manifest_path=args.manifest,
        dataset_dir=args.dataset_dir,
        dinov2_source_dir=args.dinov2_source_dir,
        protosam_source_dir=args.protosam_source_dir,
        dinov2_checkpoint=args.dinov2_checkpoint,
        medsam_checkpoint=args.medsam_checkpoint,
        output_dir=output_dir,
        seed=seed,
        keep_all_components=not args.single_component,
        min_component_pixels=args.min_component_pixels,
        alp_pooling_mode=args.alp_pooling_mode,
        alp_foreground_coverage_threshold=args.alp_foreground_coverage_threshold,
        device_name=args.device,
        max_queries=args.max_queries,
        query_split=args.query_split,
    )


def _load_manifest_records(path: Path) -> list[dict[str, str]]:
    with path.expanduser().resolve().open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().resolve().open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_query_ids(records: list[dict[str, str]]) -> list[str]:
    return [
        record["image_id"]
        for record in records
        if record["dataset_split"] == "validation_query"
        and record["exudate_present"].lower() == "true"
    ]


def _load_stable_manifest(path: Path, expected_sha256: str) -> list[dict[str, str]]:
    before = _sha256_file(path)
    if before != expected_sha256:
        raise ExperimentIntegrityError(
            "manifest SHA-256 changed before manifest read: "
            f"expected={expected_sha256}, actual={before}"
        )
    records = _load_manifest_records(path)
    after = _sha256_file(path)
    if after != expected_sha256:
        raise ExperimentIntegrityError(
            "manifest SHA-256 changed during manifest read: "
            f"expected={expected_sha256}, actual={after}"
        )
    return records


def _support_metadata(
    records: list[dict[str, str]], *, seed: int, dataset_dir: Path
) -> dict[str, str]:
    support = sample_support_records(records, shots=1, seed=seed)[0]
    image_id = support["image_id"]
    return {
        "support_image_id": image_id,
        "support_patient_id": support["patient_id"],
        "support_image_path": str(Path(support["image_path"]).expanduser().resolve()),
        "support_mask_path": str(
            dataset_dir.expanduser().resolve()
            / "masks"
            / "exudate"
            / f"{image_id}.png"
        ),
    }


def _validate_support_files(support: dict[str, str]) -> None:
    for key in ("support_image_path", "support_mask_path"):
        path = Path(support[key])
        if not path.is_file():
            raise FileNotFoundError(f"{key} does not exist: {path}")


def _validate_support_integrity(
    result: dict[str, Any],
    support_before: dict[str, str],
    support_after: dict[str, str],
) -> None:
    for key in (
        "support_image_id",
        "support_patient_id",
        "support_image_path",
        "support_mask_path",
    ):
        if support_before[key] != support_after[key]:
            raise ExperimentIntegrityError(
                f"support metadata changed during validation for {key}"
            )
    try:
        result_image_id = result["support_image_id"]
        result_patient_id = result["support_patient_id"]
    except KeyError as error:
        raise ExperimentIntegrityError(
            f"core result is missing support identity field {error.args[0]!r}"
        ) from error
    if result_image_id != support_before["support_image_id"]:
        raise ExperimentIntegrityError(
            "core support_image_id differs from pre-resolved support_image_id"
        )
    if result_patient_id != support_before["support_patient_id"]:
        raise ExperimentIntegrityError(
            "core support_patient_id differs from pre-resolved support_patient_id"
        )


def _validate_query_integrity(
    result: dict[str, Any], expected_query_ids: list[str]
) -> None:
    try:
        actual_query_ids = list(result["query_image_ids"])
        actual_count = int(result["query_image_count"])
    except (KeyError, TypeError, ValueError) as error:
        raise ExperimentIntegrityError(
            "core result is missing or has invalid query identity metadata"
        ) from error
    expected_count = len(expected_query_ids)
    if actual_count != len(actual_query_ids):
        raise ExperimentIntegrityError(
            "core query_image_count differs from the returned query_image_ids length: "
            f"count={actual_count}, ids={len(actual_query_ids)}"
        )
    if actual_count != expected_count:
        raise ExperimentIntegrityError(
            "Validation query count changed: "
            f"expected={expected_count}, actual={actual_count}"
        )
    if actual_query_ids != expected_query_ids:
        mismatch_index = next(
            (
                index
                for index, (expected, actual) in enumerate(
                    zip(expected_query_ids, actual_query_ids)
                )
                if expected != actual
            ),
            min(len(expected_query_ids), len(actual_query_ids)),
        )
        raise ExperimentIntegrityError(
            "Validation query image IDs or order changed at index "
            f"{mismatch_index}; expected_count={expected_count}, "
            f"actual_count={actual_count}"
        )


def _experiment_metadata(
    args: argparse.Namespace,
    *,
    manifest_path: Path,
    manifest_sha256: str,
    query_image_ids: list[str],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "ProtoMedSAM N=5 random support validation",
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "query_image_ids": query_image_ids,
        "query_image_count": len(query_image_ids),
        "seeds": list(MULTI_RUN_SEEDS),
        "configuration": {
            "dataset_dir": str(args.dataset_dir.expanduser().resolve()),
            "dinov2_source_dir": str(args.dinov2_source_dir.expanduser().resolve()),
            "protosam_source_dir": str(args.protosam_source_dir.expanduser().resolve()),
            "dinov2_checkpoint": str(args.dinov2_checkpoint.expanduser().resolve()),
            "medsam_checkpoint": str(args.medsam_checkpoint.expanduser().resolve()),
            "device": args.device,
            "query_split": args.query_split,
            "max_queries": args.max_queries,
            "component_policy": (
                "official_confidence_cca" if args.single_component else "all"
            ),
            "min_component_pixels": args.min_component_pixels,
            "alp_pooling_mode": args.alp_pooling_mode,
            "alp_foreground_coverage_threshold": (
                args.alp_foreground_coverage_threshold
            ),
        },
    }


def _load_or_create_experiment_metadata(
    path: Path,
    expected: dict[str, Any],
    *,
    csv_path: Path,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing != expected:
            differing_keys = sorted(
                key
                for key in set(existing) | set(expected)
                if existing.get(key) != expected.get(key)
            )
            raise ExperimentIntegrityError(
                "existing experiment_metadata.json conflicts with the current "
                f"experiment; differing top-level keys={differing_keys}"
            )
        return existing
    if csv_path.exists() and csv_path.stat().st_size > 0:
        raise ExperimentIntegrityError(
            "results_multi_run.csv exists without experiment_metadata.json; "
            "refusing to adopt unverified historical rows"
        )
    with path.open("x", encoding="utf-8") as stream:
        json.dump(expected, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
    return expected


def _read_multi_run_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        existing_fields = tuple(reader.fieldnames or ())
        if existing_fields != MULTI_RUN_FIELDS:
            raise MultiRunCsvConflictError(
                f"existing multi-run CSV schema differs: {csv_path}"
            )
        return list(reader)


def _unique_success_rows(
    rows: list[dict[str, str]],
    *,
    expected_query_count: int | None = None,
) -> dict[int, dict[str, str]]:
    successes: dict[int, dict[str, str]] = {}
    allowed_seeds = set(MULTI_RUN_SEEDS)
    for row_number, row in enumerate(rows, start=2):
        try:
            seed = int(row["seed"])
        except (KeyError, TypeError, ValueError) as error:
            raise MultiRunCsvConflictError(
                f"invalid seed in results_multi_run.csv row {row_number}"
            ) from error
        if seed not in allowed_seeds:
            raise MultiRunCsvConflictError(
                f"unexpected seed {seed} in results_multi_run.csv row {row_number}"
            )
        status = row.get("status", "")
        if status not in {"success", "failed"}:
            raise MultiRunCsvConflictError(
                f"invalid status {status!r} in results_multi_run.csv row {row_number}"
            )
        if status != "success":
            continue
        if seed in successes:
            raise MultiRunCsvConflictError(
                f"multiple success rows exist for seed {seed}; manual resolution required"
            )
        try:
            float(row["mean_dice"])
            validation_ct_count = int(row["validation_ct_count"])
            patient_dice = json.loads(row["patient_dice"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise MultiRunCsvConflictError(
                f"invalid success metrics for seed {seed} in row {row_number}"
            ) from error
        if not isinstance(patient_dice, dict):
            raise MultiRunCsvConflictError(
                f"patient_dice is not a JSON object for seed {seed}"
            )
        if (
            expected_query_count is not None
            and validation_ct_count != expected_query_count
        ):
            raise MultiRunCsvConflictError(
                f"success row for seed {seed} has validation_ct_count="
                f"{validation_ct_count}, expected={expected_query_count}"
            )
        successes[seed] = row
    return successes


def _attempt_number(rows: list[dict[str, str]], seed: int) -> int:
    return 1 + sum(row.get("seed") == str(seed) for row in rows)


def _append_multi_run_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            existing_fields = tuple(csv.DictReader(stream).fieldnames or ())
        if existing_fields != MULTI_RUN_FIELDS:
            raise ValueError(
                f"existing multi-run CSV schema differs: {csv_path}"
            )
    # Append with plain UTF-8 so an existing UTF-8 BOM is not repeated before
    # every new row. Reads use utf-8-sig and therefore accept either form.
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MULTI_RUN_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def _archive_failed_output_directory(path: Path) -> Path | None:
    if not path.exists():
        return None
    if not path.is_dir():
        raise RuntimeError(f"round output path is not a directory: {path}")
    if not any(path.iterdir()):
        return None
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f%z")
    archive = path.with_name(f"{path.name}_failed_{timestamp}")
    if archive.exists():
        raise RuntimeError(f"failed-output archive already exists: {archive}")
    path.rename(archive)
    if path.exists() or not archive.is_dir():
        raise RuntimeError(
            f"failed-output archive could not be verified: {path} -> {archive}"
        )
    return archive


def _run_single(args: argparse.Namespace) -> int:
    result = _run_validation(args, seed=args.seed, output_dir=args.output_dir)
    public = dict(result)
    public.pop("support_image_id", None)
    public.pop("support_patient_id", None)
    public.pop("coarse_patient_dice", None)
    public.pop("refined_patient_dice", None)
    public.pop("coarse_patient_hd95_pixels", None)
    public.pop("refined_patient_hd95_pixels", None)
    print(json.dumps(public, ensure_ascii=False, indent=2))
    return 0


def _failed_row(
    *,
    run_id: str,
    seed: int,
    support: dict[str, str],
    error: str,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "seed": seed,
        **support,
        "validation_ct_count": "",
        "mean_dice": "",
        "patient_mean_dice": "",
        "patient_dice": "",
        "status": "failed",
        "error": error,
        "output_dir": str(output_dir),
    }


def _print_multi_run_results(
    success_rows: dict[int, dict[str, str]],
    *,
    abort_reason: str | None,
) -> int:
    print("========================================")
    print("Multi-run ProtoMedSAM Results")
    print()
    for run_number, seed in enumerate(MULTI_RUN_SEEDS, start=1):
        row = success_rows.get(seed)
        if row is None:
            print(f"Run {run_number} (seed {seed}): NOT SUCCESSFUL")
        else:
            print(f"Run {run_number} (seed {seed}): Dice = {float(row['mean_dice']):.3f}")
    print()
    if abort_reason is not None:
        print(f"ABORTED: {abort_reason}")
        print("No aggregate N=5 Dice is reported because experiment integrity failed.")
        print("========================================")
        return 1

    dice_values = [
        float(success_rows[seed]["mean_dice"])
        for seed in MULTI_RUN_SEEDS
        if seed in success_rows
    ]
    if len(dice_values) >= 2:
        mean_dice = statistics.fmean(dice_values)
        sample_std = statistics.stdev(dice_values)
        label = "Final Dice" if len(dice_values) == len(MULTI_RUN_SEEDS) else "Partial Dice"
        print(
            f"{label}: {mean_dice:.3f} ± {sample_std:.3f} "
            f"({len(dice_values)} successful runs; {len(MULTI_RUN_SEEDS)} requested)"
        )
    elif len(dice_values) == 1:
        print(
            f"Partial Dice: {dice_values[0]:.3f}; sample standard deviation unavailable "
            f"(1 successful run; {len(MULTI_RUN_SEEDS)} requested)"
        )
    else:
        print(
            "Final Dice unavailable: no successful runs "
            f"(0 successful runs; {len(MULTI_RUN_SEEDS)} requested)"
        )
    if len(success_rows) != len(MULTI_RUN_SEEDS):
        print(
            f"WARNING: only {len(success_rows)} of {len(MULTI_RUN_SEEDS)} runs succeeded."
        )
    print("========================================")
    return 0 if len(success_rows) == len(MULTI_RUN_SEEDS) else 1


def _run_multi(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.query_split != "validation_query":
        parser.error("--multi-run supports validation_query only")
    if args.max_queries is not None:
        parser.error("--multi-run requires the complete validation set; omit --max-queries")

    multi_run_root = args.output_dir.expanduser().resolve()
    csv_path = multi_run_root / "results_multi_run.csv"
    metadata_path = multi_run_root / "experiment_metadata.json"
    manifest_path = args.manifest.expanduser().resolve()

    try:
        manifest_sha256 = _sha256_file(manifest_path)
        initial_records = _load_stable_manifest(manifest_path, manifest_sha256)
        expected_query_ids = _validation_query_ids(initial_records)
        if not expected_query_ids:
            raise ExperimentIntegrityError(
                "manifest contains no positive validation_query records"
            )
        expected_metadata = _experiment_metadata(
            args,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            query_image_ids=expected_query_ids,
        )
        _load_or_create_experiment_metadata(
            metadata_path,
            expected_metadata,
            csv_path=csv_path,
        )
        historical_rows = _read_multi_run_rows(csv_path)
        success_rows = _unique_success_rows(
            historical_rows,
            expected_query_count=len(expected_query_ids),
        )
    except (ExperimentIntegrityError, MultiRunCsvConflictError, OSError, ValueError) as error:
        print(f"Multi-run setup refused: {type(error).__name__}: {error}")
        return 1

    reference_query_ids = list(expected_query_ids) if success_rows else None
    abort_reason: str | None = None
    for run_number, seed in enumerate(MULTI_RUN_SEEDS, start=1):
        try:
            historical_rows = _read_multi_run_rows(csv_path)
            success_rows = _unique_success_rows(
                historical_rows,
                expected_query_count=len(expected_query_ids),
            )
        except (MultiRunCsvConflictError, OSError, ValueError) as error:
            abort_reason = f"{type(error).__name__}: {error}"
            break
        if seed in success_rows:
            print(f"run_{run_number} skipped: seed {seed} already has one success row")
            continue

        run_id = f"run_{run_number}_attempt_{_attempt_number(historical_rows, seed)}"
        round_output = multi_run_root / f"round_seed_{seed}"
        support = {
            "support_image_id": "",
            "support_patient_id": "",
            "support_image_path": "",
            "support_mask_path": "",
        }
        critical_integrity_failure = False
        try:
            current_hash = _sha256_file(manifest_path)
            if current_hash != manifest_sha256:
                raise ExperimentIntegrityError(
                    "manifest SHA-256 changed before validation: "
                    f"expected={manifest_sha256}, actual={current_hash}"
                )
            archived_before = _archive_failed_output_directory(round_output)
            if archived_before is not None:
                print(f"{run_id}: archived prior failed output to {archived_before}")

            records_before = _load_stable_manifest(manifest_path, manifest_sha256)
            support = _support_metadata(
                records_before,
                seed=seed,
                dataset_dir=args.dataset_dir,
            )
            _validate_support_files(support)
            if _sha256_file(manifest_path) != manifest_sha256:
                raise ExperimentIntegrityError(
                    "manifest SHA-256 changed immediately before validation"
                )

            try:
                result = _run_validation(args, seed=seed, output_dir=round_output)
            finally:
                post_validation_hash = _sha256_file(manifest_path)
            if post_validation_hash != manifest_sha256:
                raise ExperimentIntegrityError(
                    "manifest SHA-256 changed during validation: "
                    f"expected={manifest_sha256}, actual={post_validation_hash}"
                )

            records_after = _load_stable_manifest(manifest_path, manifest_sha256)
            support_after = _support_metadata(
                records_after,
                seed=seed,
                dataset_dir=args.dataset_dir,
            )
            _validate_support_integrity(result, support, support_after)
            _validate_query_integrity(result, expected_query_ids)
            actual_query_ids = list(result["query_image_ids"])
            if reference_query_ids is None:
                reference_query_ids = actual_query_ids
            elif actual_query_ids != reference_query_ids:
                raise ExperimentIntegrityError(
                    "Validation query image IDs or order differ from the first "
                    "successful round"
                )
            row: dict[str, Any] = {
                "run_id": run_id,
                "seed": seed,
                **support,
                "validation_ct_count": result["query_image_count"],
                "mean_dice": result["refined_mean_dice"],
                "patient_mean_dice": result["refined_patient_mean_dice"],
                "patient_dice": json.dumps(
                    result["refined_patient_dice"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "status": "success",
                "error": "",
                "output_dir": str(round_output),
            }
        except Exception as error:  # Preserve failed diagnostics and partial outputs.
            if isinstance(error, ExperimentIntegrityError):
                critical_integrity_failure = True
            error_text = f"{type(error).__name__}: {error}"
            try:
                current_hash = _sha256_file(manifest_path)
                if current_hash != manifest_sha256:
                    critical_integrity_failure = True
                    error_text += (
                        "; manifest hash after failure="
                        f"{current_hash}, expected={manifest_sha256}"
                    )
            except OSError as hash_error:
                critical_integrity_failure = True
                error_text += f"; manifest hash unavailable: {hash_error}"
            try:
                archived_after = _archive_failed_output_directory(round_output)
                if archived_after is not None:
                    error_text += f"; partial output archived to {archived_after}"
            except (OSError, RuntimeError) as archive_error:
                error_text += f"; failed output requires manual handling: {archive_error}"
            row = _failed_row(
                run_id=run_id,
                seed=seed,
                support=support,
                error=error_text,
                output_dir=round_output,
            )

        _append_multi_run_row(csv_path, row)
        if row["status"] == "success":
            success_rows[seed] = {key: str(value) for key, value in row.items()}
            print(f"{run_id} completed: refined mean Dice = {float(row['mean_dice']):.6f}")
        else:
            print(f"{run_id} failed: {row['error']}")
        if critical_integrity_failure:
            abort_reason = str(row["error"])
            break

    if abort_reason is None:
        try:
            final_hash = _sha256_file(manifest_path)
            if final_hash != manifest_sha256:
                abort_reason = (
                    "manifest SHA-256 changed before final statistics: "
                    f"expected={manifest_sha256}, actual={final_hash}"
                )
            else:
                success_rows = _unique_success_rows(
                    _read_multi_run_rows(csv_path),
                    expected_query_count=len(expected_query_ids),
                )
        except (MultiRunCsvConflictError, OSError, ValueError) as error:
            abort_reason = f"{type(error).__name__}: {error}"
    return _print_multi_run_results(success_rows, abort_reason=abort_reason)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.multi_run:
        return _run_multi(args, parser)
    return _run_single(args)


if __name__ == "__main__":
    raise SystemExit(main())
