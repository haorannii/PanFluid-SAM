# Technical notes

This document will grow alongside verified project code. Definitions will be connected to concrete PanFluid-SAM modules and experiments rather than added as an unrelated glossary.

## Current note: driver CUDA versus PyTorch CUDA

The CUDA version displayed by `nvidia-smi` is the maximum CUDA compatibility reported by the NVIDIA driver. It does not prove that a CUDA toolkit is installed and does not determine the CUDA runtime bundled with a PyTorch wheel. The project must record both the driver and `torch.version.cuda` from the working environment.

## Current note: patient-level data splitting

Nearby CT slices from one patient are strongly related. Randomly placing slices from the same patient in training and testing would leak patient-specific appearance and inflate apparent generalization. PanFluid-SAM therefore assigns every slice from one patient to exactly one of training, validation, or testing.
