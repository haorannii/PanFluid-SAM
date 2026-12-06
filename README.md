# PanFluid-SAM

**SAM-Based Peripancreatic Fluid Volumetry and Pancreatitis Severity Grading**

PanFluid-SAM is a graduation research project on **SAM-based few-shot medical image segmentation**. The active ten-day phase studies whether one or a few annotated CT images can define a new segmentation task without conventional task-specific training.

## Repository

- Owner: `haorannii`
- Repository: `PanFluid-SAM`
- Visibility: Private
- Default branch: `main`
- URL: <https://github.com/haorannii/PanFluid-SAM>

This is a standalone personal repository created from the original local FYP history. It is not a fork, template, organization repository, or course-project repository.

## Research question

**How can training-free SAM-based few-shot segmentation alleviate the shortage of annotated medical images for peripancreatic exudate segmentation?**

The current target name is **Exudate**. It must not be equated with a formally defined peripancreatic fluid collection until the label semantics receive medical confirmation.

## Active methods

1. **ProtoMedSAM (P0):** the official ProtoSAM one-shot framework combines a DINOv2 ViT-L/14 encoder, Adaptive Local Prototype Pooling, prototype matching, automatic bounding-box prompts, and pretrained MedSAM ViT-B refinement.
2. **UniverSeg (P0 control):** training-free support/query medical segmentation using labeled support image-mask pairs.
3. **ProtoSAM (P1 control):** the same prototype-driven automatic prompting pipeline with original SAM, used to compare SAM and MedSAM.
4. **Coarse-mask ablation (P1):** compare DINOv2/ALP prototype predictions before and after SAM or MedSAM refinement.

Conventional MedSAM fine-tuning, LoRA, PEFT, full-parameter fine-tuning, U-Net training, and nnU-Net training are outside the active scope. Existing historical work is retained.

## Verified dataset state

- 18 patient directories.
- 395 CT images: 311 BMP and 84 JPEG.
- 392 LabelMe JSON files and 392 complete image-annotation pairs.
- 1,237 polygons across eight raw label strings.
- Three images lack JSON and are not treated as negative samples.
- Provisional semantic masks: 283 pancreas-positive slices and 387 Exudate-positive slices.
- The raw label `气泡` remains unmapped pending medical clarification.

All source data, patient mapping, masks, predictions, and private metrics remain outside Git.

## Patient-level protocol

The fixed preliminary split uses seed `20261124`:

- Support Pool: 12 patients.
- Validation Query Set: 3 patients.
- Test Query Set: 3 patients.

Support images come only from the Support Pool. Query ground truth is used only for evaluation. Test masks must never be used for support selection, automatic prompts, threshold selection, or model input.

## Current real experiments

UniverSeg v1 was evaluated on 50 Exudate-positive validation slices from three patients. The run used seed `20261125`, 128 × 128 inputs, a fixed threshold of 0.5, and patient-diverse seeded support sampling.

| Support images | Support patients | Slice mean Dice | Patient mean Dice | Mean IoU | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.1780 | 0.1634 | 0.1025 | 70.4 |
| 3 | 3 | 0.4025 | 0.3563 | 0.2858 | 174.6 |
| 5 | 5 | 0.4497 | 0.4055 | 0.3185 | 278.9 |
| 10 | 10 | 0.5329 | 0.4832 | 0.3978 | 1061.2 |

These are preliminary validation results under a provisional label mapping. They are not test-set results or clinical validation.

The project ProtoMedSAM one-shot adapter has also been executed on the same 50 positive validation slices with the same single support image-mask pair. Query masks were used only after prediction for metrics. The current default preserves the Original Baseline: ALP threshold 0.95, `legacy_grid` pooling, an 8 × 8 prototype grid, and therefore a 6 × 6 pooling window on the 48 × 48 DINO feature map. The pinned ProtoSAM-compatible `official_validation` mode remains available only when explicitly selected and uses `val_wsize=2`, producing a 24 × 24 grid; it is not the default. This local pooling alignment must not be described as complete reproduction of every ProtoSAM implementation detail.

| One-shot method | Slice Dice | Patient Dice | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| UniverSeg | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 |
| Prototype coarse mask, all components | 0.3477 | 0.3199 | 0.2309 | 0.3415 | 0.4245 |
| ProtoMedSAM, all components | 0.3852 | 0.3531 | 0.2640 | 0.3842 | 0.4658 |
| Prototype coarse mask, official confidence CCA | 0.3680 | 0.3429 | 0.2495 | 0.3925 | 0.4027 |
| ProtoMedSAM, official confidence CCA | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 |
| ProtoMedSAM, aligned 2×2 pooling + official confidence CCA | 0.1549 | 0.1435 | 0.0941 | 0.3294 | 0.1233 |

These are single-seed validation results and are not evidence that one method is universally superior.

Session 005 locked the validation-selected protocol and ran the independent positive-slice test set once. All 59 evaluated slices came from the three fixed test patients. HD95 is reported in pixels because verified spatial spacing is unavailable; it must not be interpreted as millimetres.

| Test method | Prompt/support condition | Slice Dice | Patient Dice | IoU | HD95 (px) | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UniverSeg 1-shot | 1 support image from 1 support patient | 0.2038 | 0.2072 | 0.1190 | 64.56 | 0.2710 | 0.1931 |
| UniverSeg 10-shot | 10 support images from 10 support patients | 0.4932 | 0.5070 | 0.3441 | 50.56 | 0.4944 | 0.5526 |
| Prototype coarse mask | 1-shot, official confidence CCA | 0.3728 | 0.3815 | 0.2423 | 73.45 | 0.3868 | 0.3946 |
| ProtoMedSAM | 1-shot, historical 6×6 pooling, official confidence CCA | 0.3949 | 0.4060 | 0.2666 | 79.05 | 0.4302 | 0.4020 |
| MedSAM ViT-B | **Ground-truth Box Prompt (Oracle Prompt)** | 0.6561 | 0.6634 | 0.5066 | 35.44 | 0.5561 | 0.8472 |

The Oracle MedSAM row uses query ground truth to create one tight box and is not automatic segmentation or a few-shot result. ProtoMedSAM outperformed the equal-budget UniverSeg 1-shot control on overlap metrics, while UniverSeg 10-shot was stronger with ten times the support-image budget. MedSAM refinement improved mean Dice over the coarse prototype mask by 0.0221 but worsened mean HD95 by 5.60 pixels.

## Environment

- Windows local development: Intel Core i9-14900HX, RTX 5060 Laptop GPU (8 GB), 15.73 GB RAM.
- Python 3.10.22, PyTorch 2.8.0+cu129, torchvision 0.23.0+cu129.
- Professor-provided GPU resources remain available in principle, but specifications, access, and medical-data governance are `Unknown`.

## Reproducible commands

Create private semantic masks and the local patient table:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\build_fewshot_dataset.py `
  --input-dir <PRIVATE_DATASET_DIR> `
  --split data\splits\patient_split_seed20261124.json `
  --semantics configs\label_semantics.example.yaml `
  --output-dir data\processed\private\fewshot_v1 `
  --review-workbook <PRIVATE_REVIEW_WORKBOOK>
```

Run the real UniverSeg validation experiment:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\run_universeg_fewshot.py `
  --manifest <PRIVATE_MANIFEST> `
  --dataset-dir <PRIVATE_PROCESSED_DATASET> `
  --checkpoint pretrained\universeg_v1_nf64_ss64_STA.pt `
  --output-dir results\metrics\private\universeg_validation_seed20261125_nested `
  --shots 1 3 5 10 --seed 20261125 --device cuda:0
```

Paths are supplied through CLI arguments; Python source contains no machine-specific absolute path.

Run the private one-shot ProtoMedSAM validation experiment:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\run_protomed_sam_one_shot.py `
  --manifest <PRIVATE_MANIFEST> `
  --dataset-dir <PRIVATE_PROCESSED_DATASET> `
  --dinov2-source-dir <PINNED_DINOV2_SOURCE> `
  --protosam-source-dir <PINNED_PROTOSAM_SOURCE> `
  --dinov2-checkpoint <DINO_VITL14_CHECKPOINT> `
  --medsam-checkpoint <MEDSAM_VIT_B_CHECKPOINT> `
  --output-dir <PRIVATE_OUTPUT_DIR> `
  --seed 20261125 --device cuda:0
```

## Project structure

```text
configs/       Versioned configuration templates
data/          Private raw, processed, and split data (ignored)
docs/          Plans, reports, logs, and technical notes
pretrained/    Model weights (ignored)
research/      Literature review and method comparison
results/       Private predictions, figures, and metrics
scripts/       Thin command-line entry points
src/           Reusable implementation
tests/         Synthetic automated tests
third_party/   Ignored pinned external source trees
```

## Data privacy

Never commit or upload CT images, LabelMe files, patient identifiers, private split manifests, predictions, embeddings, model weights, credentials, or access tokens. A private GitHub repository does not make medical data suitable for upload.

## Status

The formal semantic-mask pipeline, real UniverSeg validation/test evaluation, ProtoMedSAM GPU smoke/validation/test evaluation, coarse-versus-refined ablation, and explicitly labelled Oracle MedSAM control are complete. DINOv2 and MedSAM weights are fully downloaded and checksum-verified. See `docs/project_status.md`, `docs/sessions/`, and `docs/reports/` for evidence and limitations.
