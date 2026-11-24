# Software environment assessment

Assessment date: 2026-11-24 (Asia/Shanghai)

## Observed state

| Tool | Status |
| --- | --- |
| Git | Installed: 2.53.0.windows.2 |
| Git identity | Configured as `haorannii`; email is configured globally |
| GitHub CLI (`gh`) | Not installed |
| Python | System interpreter at `D:\\Python\\python.exe`, version 3.14.3 |
| Python launcher | Present, but it reported no separately registered installed Python |
| Conda | Not installed |
| uv | Installed: 0.13.9 |
| pip | 25.3 for Python 3.14 |
| PyTorch in system Python | Package is discoverable but import fails |
| PyTorch in `.venv` | 2.8.0+cu129; import and CUDA tensor operation verified |
| torchvision in `.venv` | 0.23.0+cu129 |

## Isolated project environment

- Installed uv 0.13.9 as the environment manager.
- Installed the uv-managed CPython 3.10.22 runtime.
- Created `.venv` in the project root and verified that its standard-library `multiprocessing` module imports successfully.
- Added `.python-version` to request Python 3.10 for project commands.

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the reproducible environment report:

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

## System-interpreter blocking issue

Importing PyTorch in the current system Python fails with:

```text
ModuleNotFoundError: No module named '_multiprocessing'
```

This interpreter is not an acceptable project environment. Python 3.14 is also newer than the versions targeted by many candidate medical-segmentation repositories.

## Environment decision

The core stack uses Python 3.10 because MedSAM's official setup recommends it and Segmentation Models PyTorch supports Python 3.10 or newer. Current nnU-Net releases require Python 3.11 or newer, so a later nnU-Net trial may use a separate environment rather than forcing incompatible dependencies into the core environment.

The verified CUDA stack is pinned in `requirements-torch.txt`. PyTorch 2.8.0+cu129 reports CUDA runtime 12.9 and detects the RTX 5060 Laptop GPU with compute capability 12.0. A 1024 × 1024 GPU matrix multiplication completed with finite output; peak allocated memory for this smoke test was approximately 27.12 MiB.

Model-specific libraries are not yet installed. Add and pin them only after import and minimal inference/training smoke tests.

No CUDA toolkit installation is assumed from the driver-reported CUDA 12.9 value. A PyTorch binary normally supplies the required CUDA runtime components; compatibility must be verified from official PyTorch documentation.

## Validation checklist

1. Print Python executable and version.
2. Import `torch` without errors.
3. Record `torch.__version__` and `torch.version.cuda`. Verified: `2.8.0+cu129` and `12.9`.
4. Confirm `torch.cuda.is_available()` is true. Verified.
5. Allocate a tensor on the GPU and perform a simple operation. Verified with matrix multiplication.
6. Record GPU name and peak allocated memory.
7. Run the repository test suite and selected model smoke tests.
