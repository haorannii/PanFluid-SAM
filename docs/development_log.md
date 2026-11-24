# Development log

## 2026-11-24 — Phase 1 started

### Completed

- Read the project launch instructions and applied the user override from 15 days to 10 days.
- Inspected the workspace: it was empty and not a Git repository.
- Detected hardware with registry, Windows API, drive queries, and `nvidia-smi`.
- Detected installed development tools and tested the current PyTorch import.
- Established the project directory structure, privacy rules, Git exclusions, ten-day plan, and initial documentation.
- Completed an initial source-backed literature and official-repository screening pass.
- Added nine verified literature records to the structured paper table and checked that all 28 columns parse consistently, IDs are unique, and required title/status fields are populated.
- Compared U-Net, MedSAM, UniverSeg, nnU-Net, SAM, SAM 2, and SAMed against the local hardware and ten-day constraint.
- Installed uv 0.13.9, installed CPython 3.10.22, and created a working project-local `.venv`.
- Added an executable environment-report utility and a standard-library unit test.
- Installed PyTorch 2.8.0+cu129 and torchvision 0.23.0+cu129 from the official CUDA 12.9 wheel index.
- Verified CUDA availability, RTX 5060 detection, compute capability 12.0, and a finite 1024 × 1024 GPU matrix multiplication.

### Verified findings

- CPU: Intel Core i9-14900HX.
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU with 8151 MiB memory.
- RAM: 15.73 GiB total.
- Git is installed and has a global identity.
- GitHub CLI, Conda, and uv are not installed.
- System Python 3.14.3 is unsuitable because its PyTorch import fails with a missing `_multiprocessing` module.

### Initial research decision

- Core stack: compact 2D U-Net baseline, prompted MedSAM inference with constrained fine-tuning, and UniverSeg in-context few-shot inference.
- Secondary option: 2D nnU-Net if preprocessing and time allow.
- Direct task anchor: the 2026 multicenter automated PPC-volumetry study; its implementation is not currently reproducible from verified public code.

### In progress

- Initialize the local Git repository and make the first reviewed commit.
- Install and smoke-test only the selected model-specific libraries; do not download all candidate repositories or weights.

### Blockers and decisions needed

- GitHub repository creation cannot use `gh` until GitHub CLI is installed and authenticated, or another approved GitHub connection is available.
- Dataset inspection cannot start until the local data location and patient/slice naming rules are available.
- The spreadsheet artifact runtime was unavailable when validating `research/papers.csv`; a standards-based CSV parse check succeeded instead (9 rows, 28 columns, 9 unique IDs, no missing titles or verification statuses).
