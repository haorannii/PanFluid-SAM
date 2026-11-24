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

## Real-data audit result (private dataset, 2026-11-24)

- The directory contains 18 top-level patient folders, 395 images, and 392 LabelMe JSON files.
- Image formats are 311 BMP and 84 JPEG; all 395 images open successfully as 512 × 512 RGB.
- 392 image/JSON pairs are complete. Three images have no matching JSON; no JSON lacks an image.
- All 1,237 shapes are polygons. No invalid JSON, unreadable image, empty annotation, declared-size mismatch, or duplicate image hash was detected.
- Observed labels are `气泡`, `渗出`, `渗出液`, `胰`, `胰腺`, `胰腺渗出`, `胰腺渗出液`, and `胰腺渗出物`.
- The private workbook lists 18 patient names, nine annotators, and a modification flag. Eleven folder names match workbook patient names exactly; seven require a private mapping. Folder names, names, and annotators are not committed.
- A technical eight-class conversion preserved every observed label separately and produced 392 valid 512 × 512 `L` masks with values 0–8. This does not define the final binary fluid target.
- SHA-256 comparison before and after conversion confirmed zero source-file changes and zero source file-set changes.

### Required medical-label decision

Before training, the supervisor/annotator must confirm which of the eight labels belong to the segmentation target, whether `气泡` is part of a fluid collection or an exclusion/auxiliary finding, whether `胰` and `胰腺` are anatomy labels that must be excluded, and whether the four `渗出` variants are intended synonyms or distinct categories. Until confirmed, no binary peripancreatic-fluid metric is valid.

## Patient-level low-data split

The initial private split uses seed `20261124`: 12 training, 3 validation, and 3 test patients. Training subsets contain 1, 3, 5, 10, and all 12 training patients. They are nested, validation/test patients are fixed, and pairwise patient overlap is zero. The private JSON manifest remains under `data/splits/` and is excluded from Git. This split becomes the frozen experimental split only after target-label semantics are confirmed.

## UniverSeg compatibility note

UniverSeg conditions a query image on labeled support image/mask pairs at inference and does not update task-specific parameters. The official implementation requires single-channel 128 × 128 inputs normalized to [0, 1]. The local pretrained smoke test used random tensors, two support images, and the RTX 5060 GPU. It verified code, weights, tensor shapes, finite output, and memory only; it is not a medical performance experiment. Resizing 512 × 512 images to 128 × 128 may erase small or thin fluid regions, so predictions must be restored with nearest-neighbor mask interpolation and evaluated at original resolution.
