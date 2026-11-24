# Technical notes

This document will grow alongside verified project code. Definitions will be connected to concrete PanFluid-SAM modules and experiments rather than added as an unrelated glossary.

## Current note: driver CUDA versus PyTorch CUDA

The CUDA version displayed by `nvidia-smi` is the maximum CUDA compatibility reported by the NVIDIA driver. It does not prove that a CUDA toolkit is installed and does not determine the CUDA runtime bundled with a PyTorch wheel. The project must record both the driver and `torch.version.cuda` from the working environment.

## Current note: patient-level data splitting

Nearby CT slices from one patient are strongly related. Randomly placing slices from the same patient in training and testing would leak patient-specific appearance and inflate apparent generalization. PanFluid-SAM therefore assigns every slice from one patient to exactly one of training, validation, or testing.

## Phase 2: LabelMe audit and mask conversion

The preprocessing code treats source images and LabelMe JSON files as immutable input. It pairs files by their relative path and filename stem, so nested patient/study folders are preserved in generated outputs. The audit reports unmatched pairs, invalid images or JSON, empty annotations, image-size mismatches, duplicate image hashes, observed labels, shape types, and optional patient-ID parsing results.

Conversion requires an explicit class-to-mask-value mapping. It never assumes that an observed LabelMe label means peripancreatic fluid. Polygon, rectangle, and circle regions are supported, including multiple disconnected regions with the same label. Masks are saved as lossless 8-bit PNG files and optional overlays are generated for manual quality control.

Copy `configs/preprocessing.example.yaml` to a local configuration, verify the exact annotation label names, and set local input/output paths. The source paths are not hardcoded and relative YAML paths resolve relative to the configuration file, allowing the same commands on Windows and Linux:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\audit_labelme.py --config configs\preprocessing.local.yaml --report data\processed\audit.json
.\.venv\Scripts\python.exe scripts\convert_labelme.py --config configs\preprocessing.local.yaml --report data\processed\conversion.json
```

Generated reports, masks, and overlays under `data/processed/` remain excluded from Git. A successful conversion report is not sufficient quality assurance: overlays must be sampled visually before training. BMP pixel values must not be interpreted as Hounsfield Units unless their DICOM provenance and conversion are verified.
