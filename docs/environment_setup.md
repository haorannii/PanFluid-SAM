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

UniverSeg is installed from official commit `833a0c34c65e38d675e21bd48ddec6797cc03259` with `einops==0.8.2`, `nibabel==5.4.2`, and `pydantic==1.10.27`. Its official pretrained weight was loaded successfully and is stored only in the ignored `pretrained/` directory. `requirements-models.txt` records the reproducible installation source.

MedSAM official commit `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488` was verified, but its source installation did not complete because the current GitHub download connection sustained only approximately 20 KiB/s and reset repeatedly. A partial ignored archive is resumable; MedSAM is not yet installed and no MedSAM inference result is claimed.

No CUDA toolkit installation is assumed from the driver-reported CUDA 12.9 value. A PyTorch binary normally supplies the required CUDA runtime components; compatibility must be verified from official PyTorch documentation.

## ProtoSAM compatibility decision (2026-11-25)

Official ProtoSAM commit `64868c909668aac9ad517f7192a2712e88268e8f` pins PyTorch 2.0.1, torchvision 0.15.2 and Linux/CUDA 11 packages such as NCCL and triton. Installing that file wholesale into the verified Windows environment would replace the working CUDA stack.

The integration therefore uses a separate `.venv-protosam` or a minimal selective dependency install. The source archive and all checkpoints stay under ignored local directories. Runtime acceptance requires:

1. import with PyTorch 2.8.0+cu129;
2. local DINOv2 ViT-L/14 checkpoint load;
3. local MedSAM ViT-B checkpoint load;
4. one synthetic official-path forward;
5. one private CT one-shot smoke test;
6. recorded peak VRAM and no query-ground-truth input.

## Validation checklist

1. Print Python executable and version.
2. Import `torch` without errors.
3. Record `torch.__version__` and `torch.version.cuda`. Verified: `2.8.0+cu129` and `12.9`.
4. Confirm `torch.cuda.is_available()` is true. Verified.
5. Allocate a tensor on the GPU and perform a simple operation. Verified with matrix multiplication.
6. Record GPU name and peak allocated memory.
7. Run the repository test suite and selected model smoke tests.
