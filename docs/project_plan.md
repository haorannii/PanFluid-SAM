# PanFluid-SAM ten-day project plan

## Delivery constraint

The active delivery cycle is ten days. Scope and final objectives are unchanged. Work is compressed through tighter daily milestones and parallel research/documentation, while privacy and experimental-validity gates remain mandatory.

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
| 3 | Official model smoke tests and required weight plan | Selected candidates import and complete minimal inference, or blockers are documented |
| 4 | Data audit, LabelMe conversion, overlays, quality report | Counts, labels, shapes, pairing errors, and sample outputs verified |
| 5 | Patient-level splits, dataset pipeline, U-Net smoke test and training start | Leakage-safe split and end-to-end baseline step succeed |
| 6 | Baseline evaluation and pretrained MedSAM experiment | Reproducible metrics and prompt protocol recorded |
| 7 | Few-shot/in-context experiment | Support/query protocol and shot definition recorded; no test leakage |
| 8 | MedSAM fine-tuning | Resource-compatible fine-tuning run and comparison completed or blocker evidenced |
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

The minimum defensible phase delivery is one trainable baseline, one pretrained SAM inference experiment, one true few-shot or small-data experiment, and a real evaluation on a leakage-safe test set. Additional model breadth must not displace these core results.
