# Experiment log

The 2026-11-25 UniverSeg entry is a real validation experiment. Earlier entries are software compatibility smoke tests and must not be cited as segmentation performance.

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

- Project code commit: `fd09815`.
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
- Canonical output is the later `nested` run in which 1/3/5/10-shot sets are strict prefixes of one fixed support order. An earlier local output resampled each K independently and is retained only as historical private output; it is not the formal result reported in project documents.

## 2026-11-28 — ProtoMedSAM software and GPU smoke tests

- Type: software compatibility smoke tests, not medical performance evidence.
- DINOv2 source revision: `7764ea0`; model: ViT-L/14; input: synthetic 672 × 672 RGB.
- DINO result: finite feature map `1 × 1024 × 48 × 48`, finite coarse logits `1 × 2 × 48 × 48`; runtime 1.2890 s; peak allocated GPU memory 1,285.1 MiB.
- Prototype configuration: ALP `gridconv+`, 8 × 8 grid, 5 foreground and 48 background prototypes in the synthetic run.
- MedSAM source implementation: vendored Segment Anything implementation from ProtoSAM commit `64868c9...`; checkpoint `medsam_vit_b.pth`.
- MedSAM result: finite 512 × 512 prediction; runtime 0.5607 s; peak allocated GPU memory 2,776.7 MiB.
- A separate one-query real-data smoke test completed end to end; its zero Dice is a pipeline check and is not the validation result.

## 2026-11-28 — ProtoMedSAM real one-shot validation

- Type: real medical validation experiment; not a final test-set experiment.
- Task: Exudate under `ProvisionalAliasMapping`.
- Split seed: `20261124`; 12 support patients, 3 validation patients, 3 untouched test patients.
- Experiment seed: `20261125`; shot definition: one support image-mask pair from one support patient.
- Query set: 50 target-positive slices from three fixed validation patients.
- Leakage control: support selection did not read validation/test masks; query masks were used only after prediction; no query-ground-truth prompt or best-mask selection was used.
- Input path: support image + mask and query image → DINOv2 features → ALP prototypes → cosine matching → coarse mask → connected-component box → MedSAM refined mask.
- Training: none; no optimizer or task-specific parameter update.

| Component policy | Stage | Slice Dice | Patient Dice | IoU | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All components | Coarse | 0.3477 | 0.3199 | 0.2309 | 0.3415 | 0.4245 |
| All components | MedSAM refined | 0.3852 | 0.3531 | 0.2640 | 0.3842 | 0.4658 |
| Official confidence CCA | Coarse | 0.3680 | 0.3429 | 0.2495 | 0.3925 | 0.4027 |
| Official confidence CCA | MedSAM refined | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 |

- All-component run: mean 16.44 and maximum 28 automatic boxes per slice; zero empty coarse predictions; DINO/MedSAM peak memory 1,297.3/2,791.4 MiB.
- Official CCA run: exactly one selected component per slice; zero empty predictions; DINO/MedSAM total runtimes 16.09/12.81 s for 50 slices.
- Official CCA refinement changed Dice by +0.0407 on average: 26 improved, 21 degraded, and 3 tied.
- Failure boundary: the lowest-performing patient remained poor after refinement; private visual review showed coarse false positives on non-target soft tissue and missed/small target regions. MedSAM cannot recover a target that upstream prototype matching failed to localize.
- Final test set: not accessed and not run.
