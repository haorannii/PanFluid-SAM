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

- The 8 GiB-class GPU is suitable for a 2D U-Net baseline and carefully configured inference.
- Full end-to-end fine-tuning of large SAM encoders is likely to exceed practical GPU memory. Start with frozen encoders, mask-decoder training, cached embeddings, mixed precision, small batches, and gradient accumulation.
- The machine has adequate disk space for selected repositories and necessary weights, but downloads must remain selective.
- Available system memory was low during inspection. Close memory-heavy applications before preprocessing or training and monitor data-loader worker counts.

## Required follow-up

- GPU execution is verified with PyTorch 2.8.0+cu129; repeat the check after future environment changes.
- Record peak GPU memory during each smoke test and experiment.
- Recheck free RAM immediately before training.
