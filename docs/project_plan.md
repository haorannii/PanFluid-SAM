# PanFluid-SAM ten-day project plan

## Delivery constraint

The active delivery cycle is ten days. Scope and final objectives are unchanged. Work is compressed through tighter daily milestones and parallel research/documentation, while privacy and experimental-validity gates remain mandatory.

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

## Priority under schedule pressure

The minimum defensible phase delivery is one trainable baseline, one pretrained SAM inference experiment, one true few-shot or small-data experiment, and a real evaluation on a leakage-safe test set. Additional model breadth must not displace these core results.
