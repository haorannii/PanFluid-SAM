# Candidate model comparison

Assessment date: 2026-11-24. Hardware basis: RTX 5060 Laptop GPU with 8151 MiB VRAM and 15.73 GiB system RAM.

| Candidate | Role | Pretrained weights | Prompt/support mechanism | Custom training | Local feasibility | License | Initial decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net via Segmentation Models PyTorch | Supervised 2D baseline | ImageNet-pretrained encoders available | None; automatic after training | Yes | High on 8 GiB; Python >=3.10 | MIT core, encoder licenses require review | **Select** as first trainable baseline |
| MedSAM ViT-B | Medical foundation model | Official checkpoint | Bounding box | Official training code; local plan must freeze most parameters | Inference likely feasible; 1024 input and fine-tuning require smoke tests | Apache-2.0 repository | **Select** for prompted inference and constrained fine-tuning |
| UniverSeg | In-context few-shot segmentation | Official weights | Support images and masks | No task-specific update required | High; 128 × 128 input reduces compute but may erase small targets | Apache-2.0 code; OpenRAIL++-M research-use weights | **Select** for genuine few-shot experiment |
| nnU-Net v2 | Self-configuring supervised baseline | Task-specific public weights exist, but not for this target | None after task training | Yes | Medium/low within ten days; 2D config is more realistic than full 3D | Apache-2.0 | Secondary strong baseline if time permits |
| SAM | General foundation model | Official ViT-B/L/H checkpoints | Points, boxes, masks, or automatic-mask generation | Fine-tuning is not the repository's primary workflow | ViT-B inference feasible; medical domain gap expected | Apache-2.0 | Comparison/reference only |
| SAM 2.1 | Image/video foundation model | Tiny/small/base+/large checkpoints | Points, boxes, masks; propagation for video | Official training/fine-tuning code | Tiny/small are plausible; medical adaptation and Windows CUDA extension add risk | Apache-2.0 for code/checkpoints | Optional, not a core ten-day experiment |
| SAMed | LoRA adaptation of SAM | LoRA checkpoints for Synapse | Semantic task-specific output | Yes | Low: official prerequisites use Ubuntu, Python 3.7.11, PyTorch 1.9.1 and training used two RTX 3090 GPUs | MIT | Do not prioritize on this Windows machine |

## Recommended experiment stack

### 1. U-Net baseline

Use `segmentation_models.pytorch` with a small encoder such as ResNet-18 or ResNet-34 after compatibility testing. It gives a transparent supervised baseline, supports 2D CT-like inputs, and is realistic on 8 GiB VRAM. It is not a genuine few-shot method even if trained on few patients; label it as a small-data supervised baseline.

Official source: <https://github.com/qubvel-org/segmentation_models.pytorch>

### 2. MedSAM ViT-B

Run official inference with manually supplied boxes first. Evaluate both a practical prompt protocol and, if used, a separate oracle ground-truth-box protocol. Fine-tuning should start by freezing image and prompt encoders and training only the mask decoder. Cache image embeddings only if it matches the chosen training method and preserves augmentation semantics.

Official source and checkpoint instructions: <https://github.com/bowang-lab/MedSAM>

### 3. UniverSeg

Use training-patient examples as the support set and unseen test patients as queries. Evaluate several support-image counts only if those images remain nested and leakage-free. Report support patients separately from support slices. Retain full-resolution masks for evaluation after restoring prediction size with nearest-neighbor interpolation.

Official source and weights: <https://github.com/JJGO/UniverSeg>

## Deferred candidates

- **nnU-Net v2:** valuable if the data pipeline is stable early enough for a 2D run; its default multi-fold training could consume too much of the schedule.
- **LiteMedSAM:** promising for resource constraints, but branch-specific dependencies, checkpoint, license inheritance, and Windows behavior require a dedicated smoke test before selection.
- **SAM 2/MedSAM2:** potentially useful for inter-slice propagation, but the current BMP dataset may lack verified complete consecutive volumes and spatial metadata.

## Fair-comparison rules

- Do not compare automatic U-Net output directly with MedSAM output without stating the box source.
- Do not call UniverSeg “fine-tuned” if model parameters are unchanged.
- Use the same patient-level test split and post-processing policy where model interfaces permit.
- Report input resolution and any connected-component filtering for every model.
- Keep oracle-prompt results separate from deployable prompt/automatic results.
