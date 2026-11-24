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
- Installed GitHub CLI 2.105.0, then stopped its broad OAuth flow at the user's request.
- Configured repository-scoped authentication through Git Credential Manager using a fine-grained token restricted by the user to `haorannii/PanFluid-SAM`.
- Verified the exact remote as a new personal repository: owner `haorannii`, private visibility, default branch `main`, and `Fork=False`.
- Completed the first push to `https://github.com/haorannii/PanFluid-SAM` while preserving the full local commit history.
- Adopted a two-environment compute strategy: verified local development plus optional professor-provided GPU resources whose specifications remain unknown.

### Verified findings

- CPU: Intel Core i9-14900HX.
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU with 8151 MiB memory.
- RAM: 15.73 GiB total.
- Git is installed and has a global identity.
- GitHub CLI 2.105.0 and uv 0.13.9 are installed; Conda is not installed.
- System Python 3.14.3 is unsuitable because its PyTorch import fails with a missing `_multiprocessing` module.

### Initial research decision

- Core stack: compact 2D U-Net baseline, prompted MedSAM inference with constrained fine-tuning, and UniverSeg in-context few-shot inference.
- Secondary option: 2D nnU-Net if preprocessing and time allow.
- Direct task anchor: the 2026 multicenter automated PPC-volumetry study; its implementation is not currently reproducible from verified public code.

### In progress

- Validate the Phase 2 preprocessing pipeline against the real dataset after its local path, exact label names, and patient/slice naming rules are supplied.
- Install and smoke-test only the selected model-specific libraries; do not download all candidate repositories or weights.

## 2026-11-24 — Phase 2 preprocessing implementation

### Completed

- Added portable YAML configuration loading with no machine-specific paths in Python source.
- Added read-only LabelMe dataset auditing for image/JSON pairing, labels, shapes, invalid files, empty annotations, size mismatches, duplicate-image hashes, and optional patient-ID parsing.
- Added explicit-label rasterization for polygon, rectangle, and circle annotations, including multiple disconnected regions.
- Added lossless PNG mask output and optional overlay generation for manual quality control.
- Added thin command-line entry points and generic synthetic unit tests that contain no patient data and are not treated as experimental evidence.
- Pinned direct Phase 2 dependencies (`Pillow` and `PyYAML`) for reproducibility.

### Blockers and decisions needed

- Final binary target-mask construction is blocked on medical confirmation of eight observed LabelMe label meanings and merge/exclusion rules.
- Professor-provided GPU specifications, server operating environment, storage, and access method remain unknown.
- The spreadsheet artifact runtime was unavailable when validating `research/papers.csv`; a standards-based CSV parse check succeeded instead (9 rows, 28 columns, 9 unique IDs, no missing titles or verification statuses).

## 2026-11-24 — Few-shot/SAM research direction revision

### Completed

- Made SAM-based few-shot learning and data-efficient fine-tuning the permanent core research direction; reclassified U-Net as a necessary baseline only.
- Audited the private real dataset without modifying source files: 18 patient folders, 395 images, 392 JSON files, 392 complete pairs, and 1,237 polygon annotations.
- Preserved all eight observed labels as distinct technical classes and converted all 392 paired annotations successfully; no label was skipped and no conversion failed.
- Verified source immutability by comparing SHA-256 hashes and the source file set before and after conversion.
- Read the private audit workbook through a read-only spreadsheet workflow and confirmed 18 patient records, nine annotators, and seven folder/workbook naming mismatches.
- Implemented and tested leakage-safe patient-level splitting with nested 1/3/5/10/all training-patient subsets.
- Generated the ignored private split manifest with seed `20261124`: 12 train, 3 validation, and 3 test patients; pairwise overlap is zero.
- Installed UniverSeg from official commit `833a0c34c65e38d675e21bd48ddec6797cc03259` and loaded the official research-use pretrained weight.
- Completed synthetic CUDA smoke tests for both uninitialized and pretrained UniverSeg; official pretrained forward inference succeeded.
- Verified MedSAM official commit `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`. Source installation remains incomplete because of a slow/resetting GitHub connection; no MedSAM inference is claimed.

### Current blockers

- The eight annotation labels require a medical merge/exclusion decision before any binary fluid-segmentation training or metric calculation.
- Visual overlay sampling remains required after the final target-mask rule is fixed.
- MedSAM source/checkpoint acquisition must resume through a more stable network path; the partial source archive is local and ignored.
