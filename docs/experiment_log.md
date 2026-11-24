# Experiment log

No medical accuracy experiment has been run yet. The entries below are software compatibility smoke tests and must not be cited as segmentation performance.

Every experiment entry must record the date, code commit, configuration, dataset split identifier, seed, patient counts, prompt/support protocol, environment, hardware, runtime, peak GPU memory, metrics, output paths, and observed failures.

## 2026-11-24 — UniverSeg architecture smoke test

- Purpose: verify official UniverSeg code compatibility with Python 3.10.22, PyTorch 2.8.0+cu129, and RTX 5060 Laptop GPU.
- Official code commit: `833a0c34c65e38d675e21bd48ddec6797cc03259`.
- Input: random tensors only; query shape `1 × 1 × 128 × 128`, two support images and masks.
- Weights: none (`pretrained=False`).
- Result: finite output with shape `1 × 1 × 128 × 128`.
- Parameters: 1,182,785.
- First measured forward time: 0.3550 seconds.
- Peak allocated CUDA memory: 121.4 MiB.
- Interpretation: environment/interface verification only.

## 2026-11-24 — UniverSeg official pretrained-weight smoke test

- Official weight size: 4,748,449 bytes.
- Local SHA-256: `62C98C48C08BC05F84ED19187844D5EB7E6B7A48D2F690F2033FD8DE04543884`.
- License constraint: OpenRAIL++-M research use as stated by the official repository.
- Weight loading: zero missing keys and zero unexpected keys.
- Input: random tensors only, using the same two-support interface.
- Result: finite output with shape `1 × 1 × 128 × 128`.
- Forward time: 0.1692 seconds.
- Peak allocated CUDA memory: 121.4 MiB.
- Interpretation: official model execution is locally feasible; Dice/IoU are not applicable to this random-input smoke test.

## 2026-11-24 — MedSAM acquisition attempt

- Official code commit: `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`.
- Outcome: not installed and not executed.
- Observed blocker: GitHub downloads reset or sustained approximately 20 KiB/s. A partial ignored source archive was retained for resumable download.
- Claim boundary: no MedSAM model result, checkpoint load, inference, or memory measurement has been completed.
