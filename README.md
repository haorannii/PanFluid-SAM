# PanFluid-SAM

**SAM-Based Peripancreatic Fluid Volumetry and Pancreatitis Severity Grading**

**基于 SAM 的胰周积液体积定量与胰腺炎严重程度分级**

PanFluid-SAM is a data-efficient medical image segmentation project for peripancreatic fluid on CT images. The current ten-day delivery phase focuses on a reproducible 2D segmentation pipeline, patient-level evaluation, pretrained foundation-model inference, and a small-data learning experiment.

## Repository

- Owner: `haorannii`
- Repository: `PanFluid-SAM`
- Visibility: Private
- Default branch: `main`
- URL: <https://github.com/haorannii/PanFluid-SAM>

This is a standalone personal repository created from the existing local FYP history. It is not a fork, template, copy, organization repository, or course-project repository.

## Project overview

- Data currently reported: approximately 18 patients and 392 annotated 2D CT slices; exact counts remain unverified.
- Source format: BMP images with LabelMe JSON annotations.
- Primary framework: PyTorch.
- Development platform: Windows with an NVIDIA laptop GPU.
- Repository policy: code and non-sensitive documentation only. Patient data must never be committed or uploaded.

## Research question

How can SAM-based few-shot learning and data-efficient fine-tuning alleviate the shortage of annotated medical images for peripancreatic fluid segmentation?

如何利用基于 SAM 的小样本学习与高效微调技术，缓解胰周积液医学图像分割中的标注数据不足问题？

## Current objectives

1. Quantify performance as the number of annotated training patients changes under a fixed patient-level validation/test split.
2. Evaluate genuine support/query few-shot or in-context segmentation with UniverSeg.
3. Evaluate pretrained MedSAM with explicitly documented prompt sources.
4. Perform at least one real SAM/MedSAM parameter-update experiment using limited labeled patients.
5. Compare full or decoder-only fine-tuning with a parameter-efficient strategy such as LoRA where feasible.
6. Retain U-Net only as a reproducible low-data supervised baseline.
7. Build a reliable segmentation foundation for later volumetry and severity grading without overstating what the current BMP data supports.

Three-dimensional volumetry and pancreatitis severity grading remain long-term project goals. They are not claimed as completed in this phase.

## Method priority

- **P0 core:** UniverSeg support/query inference; MedSAM limited-data fine-tuning; SAM/MedSAM parameter-efficient adaptation; nested training-patient scaling experiments.
- **P1 controls:** U-Net low-data supervised baseline; pretrained MedSAM without task fine-tuning; fine-tuned MedSAM; LoRA or a comparable parameter-efficient method.
- **P2 exploration:** SAMed, LiteMedSAM, MedSAM2, SSL-ALPNet, CAT-Net, and automatic prompts after code/weight/license verification.

Low-data supervised learning is not automatically called few-shot learning. Support/query inference, transfer learning, fine-tuning, in-context learning, meta-learning, and data augmentation are reported separately.

## Compute strategy

PanFluid-SAM uses two complementary environments:

- **Environment A — Local development:** code development, data preprocessing, LabelMe conversion, model inference, smoke tests, debugging, small-scale training, evaluation, and visualization on the RTX 5060 Laptop GPU with 8 GB VRAM.
- **Environment B — Professor-provided GPU resources:** conditional use for larger fine-tuning runs, higher-resolution training, repeated seeds, patient-level cross-validation, more complex models, and hyperparameter optimization.

Environment B specifications and access are not yet known. Candidate models will not be excluded solely because of local VRAM, but no server capability will be assumed before verification. Medical data may be transferred to professor-provided infrastructure only after applicable school, ethics, data-provider, privacy, storage, and access-control requirements are confirmed.

Python code must remain portable across Windows and Linux: paths use `pathlib` and configuration/CLI inputs, while training parameters such as device, batch size, mixed precision, and checkpoints remain configurable.

## Installation

The existing system Python 3.14 installation is not a valid project environment. A verified project-local environment now uses Python 3.10.22, PyTorch 2.8.0+cu129, and torchvision 0.23.0+cu129. CUDA tensor execution succeeds on the RTX 5060 Laptop GPU. Do not install project packages into the system interpreter.

Planned environment:

- Python 3.10.22 in `.venv`.
- The pinned CUDA stack in `requirements-torch.txt`.
- Project dependencies pinned only after successful local smoke tests.

See `docs/environment_setup.md` for the verified status.

## Usage, training, and evaluation

Phase 2 now provides tested LabelMe audit and conversion entry points. Copy `configs/preprocessing.example.yaml` to an ignored `*.local.yaml` file, set the real input/output paths, and replace the example label mapping only after checking the exact LabelMe label names.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\audit_labelme.py --config configs\preprocessing.local.yaml --report data\processed\audit.json
.\.venv\Scripts\python.exe scripts\convert_labelme.py --config configs\preprocessing.local.yaml --report data\processed\conversion.json
```

The equivalent Linux commands use `PYTHONPATH=src` and the environment's Python executable. Generated masks, overlays, reports, and local configurations remain excluded from Git. Patient-level split generation, training, inference, and evaluation interfaces are still in progress.

Primary metrics will include Dice, IoU, precision, recall/sensitivity, and HD95 when meaningful. Results will be reported at patient and slice levels with explicit empty-mask rules.

## Experimental results

**In Progress.** No model performance numbers are reported until they come from reproducible local runs on the real dataset.

## Project structure

```text
configs/           Experiment configuration
data/              Local raw, processed, and split data (ignored by Git)
docs/              Plans, reports, logs, and technical notes
experiments/       Reproducible experiment records
research/          Literature review and model comparison
results/           Local predictions, figures, and metrics
scripts/           Command-line entry points
src/               Reusable project code
tests/             Automated tests
third_party/       Documented external code only
```

## Ten-day roadmap

1. Project initialization, hardware/software audit, and research launch.
2. Literature review, repository verification, model selection, and environment setup.
3. Candidate-model smoke tests and necessary weight acquisition.
4. Data audit, LabelMe conversion, overlays, and quality report.
5. Patient split, dataset pipeline, and U-Net training start.
6. U-Net evaluation and pretrained MedSAM experiment.
7. Few-shot/in-context segmentation experiment.
8. MedSAM fine-tuning experiment.
9. Unified evaluation, visualization, and failure analysis.
10. Reproducibility check, documentation, and phase delivery.

## Data privacy statement

Do not commit or upload CT images, annotations, patient identifiers, split files containing identifiers, predictions containing patient information, model weights derived from private data, credentials, or access tokens. A private GitHub repository does not make patient data suitable for upload.

## License and third-party acknowledgements

The project license is not yet selected. Third-party repositories, weights, licenses, versions, and source commits must be recorded before integration. Their licenses remain controlling for their respective code and assets.

## Status

Real-data auditing, technical mask conversion, an initial patient-level split, and a pretrained UniverSeg smoke test are complete. Final binary target-mask semantics still require confirmation before model accuracy experiments. See `docs/development_log.md` for verified work and open blockers.
