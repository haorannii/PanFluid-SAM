# PanFluid-SAM ten-day project plan

## Delivery constraint

The active delivery cycle is ten days. Scope and final objectives are unchanged. Work is compressed through tighter daily milestones and parallel research/documentation, while privacy and experimental-validity gates remain mandatory.

The primary deliverable is evidence that SAM-based few-shot learning and data-efficient adaptation can reduce dependence on expert annotations. A conventional U-Net result alone is not a sufficient project outcome.

## Compute allocation

- **Environment A:** local Windows development on RTX 5060 Laptop GPU (8 GB). Owns preprocessing, smoke tests, debugging, small runs, inference, metrics, and visualization.
- **Environment B:** professor-provided GPU resources, specifications currently unknown. May own high-resolution or fuller fine-tuning, repeated seeds, patient-level cross-validation, complex training, and hyperparameter optimization after access and medical-data governance are verified.
- Scientific candidates are not rejected solely because they exceed local training VRAM. Every such candidate must still have a locally testable code path and a documented Environment B plan.

## Portability requirements

- Use `pathlib`; do not hardcode Windows absolute paths in Python source.
- Store paths and experiment parameters in YAML templates or command-line arguments.
- Support Windows and Linux path semantics.
- Allow explicit CPU/GPU device selection, flexible batch size, mixed precision, checkpoint saving, and resume.
- Record exact dependencies and environment-specific launch commands.
- Keep patient data outside Git and outside the source checkout where practical.

## Daily plan

| Day | Main deliverables | Exit criteria |
| --- | --- | --- |
| 1 | Repository, hardware/software audit, safety rules, research launch | Local repository exists; reports record verified state; literature queries started |
| 2 | Literature synthesis, candidate repository verification, model shortlist, isolated environment | Evidence-backed shortlist and compatible Python/PyTorch environment |
| 3 | Official UniverSeg and MedSAM compatibility tests and weight plan | UniverSeg pretrained inference succeeds; MedSAM code/checkpoint state and blockers are measured |
| 4 | Real-data audit, LabelMe conversion, overlays, and patient mapping | Counts, labels, shapes, pairing errors, source immutability, and sample outputs verified |
| 5 | Frozen patient-level split, dataset pipeline, and low-data U-Net baseline | Leakage-safe 1/3/5/10/all subsets and an end-to-end baseline step succeed |
| 6 | Pretrained MedSAM experiment and initial SAM parameter update | Prompt protocol is fixed; at least one limited-data update run completes |
| 7 | UniverSeg support/query experiment | Image-shot and patient-shot definitions are explicit; support never uses test patients |
| 8 | MedSAM fine-tuning and parameter-efficient comparison | Decoder-only/full/LoRA choice is justified and compared under matched prompts |
| 9 | Unified evaluation, plots, and failure analysis | Comparable protocol, metrics, visualizations, and failure cases |
| 10 | Reproduction check, documentation, and delivery | Clean instructions, tracked artifacts, final report, and remaining-work list |

## Non-negotiable gates

- No patient data in Git or external services.
- Patient-level split only.
- No test-set tuning or support selection.
- No fabricated results or unverified citations.
- No long training before an end-to-end smoke test.
- Prompt source and automation level must be stated for every SAM experiment.
- No transfer of medical data to Environment B until governance and access controls are confirmed.

## Priority under schedule pressure

The minimum defensible phase delivery is one low-data supervised baseline, one pretrained MedSAM inference experiment, one SAM/MedSAM parameter-update experiment, one genuine support/query or in-context experiment, and a scaling comparison on a leakage-safe fixed test set. Additional model breadth must not displace these core results.

## Fixed comparison framework

- Initial private split: 12 training patients, 3 validation patients, and 3 test patients, seed `20261124`.
- Nested training groups: 1, 3, 5, 10, and all 12 available training patients.
- Validation and test groups remain fixed across the scaling study.
- The split is structurally valid but becomes the final frozen experimental split only after target-label semantics and mask policy are confirmed.
- Repeated seeds are optional on the local machine and prioritized for professor-provided compute after governance approval.
