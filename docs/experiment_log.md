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

## 2026-11-25 — UniverSeg real Exudate validation

- Code state: working tree for the current task; commit recorded in the session report after commit.
- Model: official UniverSeg v1, commit `833a0c34c65e38d675e21bd48ddec6797cc03259`.
- Checkpoint SHA-256: `62C98C48C08BC05F84ED19187844D5EB7E6B7A48D2F690F2033FD8DE04543884`.
- Task: Exudate under `ProvisionalAliasMapping`.
- Split: seed `20261124`; support 12 patients, validation 3 patients, test 3 patients.
- Experiment seed: `20261125`.
- Support protocol: positive Support Pool slices only; one fixed patient-diverse seeded round-robin order; each K-shot set is the K-item prefix; shot is one image-mask pair.
- Query protocol: 50 Exudate-positive slices from three fixed validation patients. Test Query was not used.
- Input: one-channel 128 × 128; image min-max normalization; support mask nearest-neighbour resize.
- Output: sigmoid probability restored to original 512 × 512 with bilinear interpolation, then threshold 0.5.
- Training: none; no task-specific parameter update.

| Shot | Support patients | Slice Dice | Patient Dice | IoU | Precision | Recall | Mean s/slice | Peak VRAM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 | 0.0069 | 70.4 |
| 3 | 3 | 0.4025 | 0.3563 | 0.2858 | 0.5169 | 0.3921 | 0.0058 | 174.6 |
| 5 | 5 | 0.4497 | 0.4055 | 0.3185 | 0.5535 | 0.4893 | 0.0079 | 278.9 |
| 10 | 10 | 0.5329 | 0.4832 | 0.3978 | 0.5796 | 0.6047 | 0.0188 | 1061.2 |

- 10-shot patient Dice across three patients: minimum 0.1844, mean 0.4832, maximum 0.6408.
- Empty-mask rule is implemented and tested; this positive-only run did not include empty ground truth.
- Limitations: one seed, three validation patients, provisional semantics, positive slices only, 128 × 128 information loss risk.
