"""Collect a privacy-safe snapshot of the local development environment."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run_command(command: list[str]) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {"available": False, "output": None}

    try:
        completed = subprocess.run(
            [executable, *command[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": True, "output": None, "error": type(exc).__name__}

    output = (completed.stdout or completed.stderr).strip()
    return {
        "available": True,
        "return_code": completed.returncode,
        "output": output or None,
    }


def _torch_status() -> dict[str, Any]:
    try:
        import torch
    except ModuleNotFoundError:
        return {"installed": False}
    except Exception as exc:  # Import failures are important diagnostic evidence.
        return {
            "installed": True,
            "import_ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    cuda_available = torch.cuda.is_available()
    return {
        "installed": True,
        "import_ok": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def collect_environment(workspace: Path) -> dict[str, Any]:
    """Return non-sensitive hardware and software facts for reproducibility."""

    disk = shutil.disk_usage(workspace)
    return {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "workspace_disk": {
            "total_gib": round(disk.total / 2**30, 2),
            "free_gib": round(disk.free / 2**30, 2),
        },
        "git": _run_command(["git", "--version"]),
        "nvidia_smi": _run_command(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        ),
        "torch": _torch_status(),
    }


def main() -> None:
    workspace = Path.cwd().resolve()
    print(json.dumps(collect_environment(workspace), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
