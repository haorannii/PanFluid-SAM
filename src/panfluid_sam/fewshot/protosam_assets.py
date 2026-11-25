"""Integrity checks for pinned ProtoSAM source and official checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

PROTOSAM_COMMIT = "64868c909668aac9ad517f7192a2712e88268e8f"
PROTOSAM_ARCHIVE_SHA256 = "4827E86B571AD5C02E580E850B6C7E96948E0B9BA430A8EB47A8917CDA474212"
DINO_VITL14_SIZE = 1_217_586_395
MEDSAM_VIT_B_SIZE = 375_049_145
MEDSAM_VIT_B_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"

REQUIRED_SOURCE_FILES = (
    "models/ProtoMedSAM.py",
    "models/ProtoSAM.py",
    "models/grid_proto_fewshot.py",
    "models/alpmodule.py",
    "validation_protosam.py",
    "config_ssl_upload.py",
    "LICENSE",
)


def _digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def validate_protosam_assets(
    source_dir: str | Path,
    dino_checkpoint: str | Path,
    medsam_checkpoint: str | Path,
    *,
    calculate_sha256: bool = True,
) -> dict[str, Any]:
    """Return exact source/checkpoint status without trying to load partial files."""

    source = Path(source_dir).expanduser().resolve()
    dino = Path(dino_checkpoint).expanduser().resolve()
    medsam = Path(medsam_checkpoint).expanduser().resolve()
    missing_source = [relative for relative in REQUIRED_SOURCE_FILES if not (source / relative).is_file()]

    def file_status(path: Path, expected_size: int, expected_md5: str | None = None) -> dict[str, Any]:
        if not path.is_file():
            return {"exists": False, "complete": False, "size": None}
        size = path.stat().st_size
        result: dict[str, Any] = {
            "exists": True,
            "complete": size == expected_size,
            "size": size,
            "expected_size": expected_size,
        }
        if size == expected_size:
            if expected_md5 is not None:
                result["md5"] = _digest(path, "md5")
                result["md5_matches"] = result["md5"] == expected_md5
            if calculate_sha256:
                result["sha256"] = _digest(path, "sha256")
        return result

    dino_status = file_status(dino, DINO_VITL14_SIZE)
    medsam_status = file_status(medsam, MEDSAM_VIT_B_SIZE, MEDSAM_VIT_B_MD5)
    ready = (
        not missing_source
        and dino_status.get("complete", False)
        and medsam_status.get("complete", False)
        and medsam_status.get("md5_matches", False)
    )
    return {
        "protosam_commit": PROTOSAM_COMMIT,
        "source_complete": not missing_source,
        "missing_source_files": missing_source,
        "dino_vitl14": dino_status,
        "medsam_vit_b": medsam_status,
        "ready_for_runtime_smoke_test": ready,
    }
