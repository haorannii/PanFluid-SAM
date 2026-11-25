# Hardware assessment

Assessment date: 2026-11-24 (Asia/Shanghai)

## Verified configuration

| Component | Observed value | Method/status |
| --- | --- | --- |
| CPU | Intel Core i9-14900HX | Windows registry |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU | `nvidia-smi` |
| GPU memory | 8151 MiB total; 6706 MiB free during inspection | `nvidia-smi` snapshot |
| NVIDIA driver | 577.05 | `nvidia-smi` |
| Driver-reported CUDA compatibility | CUDA 12.9 | `nvidia-smi`; this is not a local toolkit version |
| Physical memory | 15.73 GiB total; 3.85 GiB available during inspection | Windows `GlobalMemoryStatusEx` snapshot |
| D: free space | 280.14 GiB | PowerShell drive query |
| OS | Windows Home China, display version 25H2, build 26200.9974 | Windows registry |

## Implications

- The 8 GiB-class GPU is suitable for UniverSeg and carefully configured ProtoSAM/ProtoMedSAM inference, subject to measured peak memory.
- Conventional task-specific training is outside the active phase. Memory work therefore prioritizes inference mode, sequential feature processing, mixed precision where numerically safe, and avoiding unnecessary simultaneous model copies.
- The machine has adequate disk space for selected repositories and necessary weights, but downloads must remain selective.
- Available system memory was low during inspection. Close memory-heavy applications before preprocessing or training and monitor data-loader worker counts.

## Two-environment compute strategy

### Environment A — Local development

Use the verified local computer for development, preprocessing, LabelMe JSON-to-mask conversion, training-free few-shot inference, smoke tests, debugging, evaluation, and visualization. Local resource constraints should shape smoke-test sizes and debugging settings, not automatically eliminate scientifically valuable candidates.

### Environment B — Professor-provided GPU resources

Professor-provided compute may be used for higher input resolution, repeated random seeds, patient-level cross-validation, and more expensive inference comparisons.

The GPU model, VRAM, CPU, RAM, operating system, scheduler, storage, network, and access method are currently `Unknown`. No experiment plan may claim or depend on a specific server configuration until it is measured. Medical-data use requires prior confirmation of school and data-provider privacy, ethics, security, access-control, and storage requirements.

## Model-selection implication

An 8 GB local VRAM estimate is no longer an exclusion criterion by itself. Candidate models should be classified as:

1. locally runnable;
2. locally smoke-testable but requiring Environment B for the intended experiment; or
3. unsuitable for reasons independent of compute, such as licensing, unavailable code, irreproducibility, or poor task fit.

## Required follow-up

- GPU execution is verified with PyTorch 2.8.0+cu129; repeat the check after future environment changes.
- Record peak GPU memory during each smoke test and experiment.
- Recheck free RAM immediately before large inference batches.

## Few-shot inference measurements (2026-11-25)

The real UniverSeg validation run confirms that 1/3/5/10 support images fit locally. Peak allocated memory increased from 70.4 MiB at 1-shot to 1,061.2 MiB at 10-shot. This measurement applies only to UniverSeg at 128 × 128; it does not establish ProtoMedSAM feasibility.

ProtoMedSAM combines DINOv2 ViT-L/14 and MedSAM ViT-B with 672/1024-resolution processing. Its actual peak VRAM remains `Unknown` until both official checkpoints are verified and a smoke test runs. If 8 GB is insufficient, reduce concurrent cached features or move inference/repeated runs to Environment B after governance approval; do not replace the model merely from an unmeasured estimate.
