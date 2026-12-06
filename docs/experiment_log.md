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

## 2026-11-29 — Session 005 real-data smoke tests

- Purpose: verify the refactored query-truth isolation, explicit split selection, HD95, and Oracle control before independent test evaluation.
- Code baseline: `34dc38f8632a876be8c3e4c7a8390aec7674d6cd` plus Session 005 working-tree changes.
- Query split: validation only; one positive slice per model path.
- ProtoMedSAM: official confidence CCA, one support image-mask pair, automatic prototype-derived box, finite coarse/refined outputs.
- MedSAM control: one tight query-GT box, explicitly labelled `Ground-truth Box Prompt (Oracle Prompt)` and `automatic_segmentation=false`.
- Result use: execution validation only; the single-slice values are not cited as performance evidence.

## 2026-11-29 — Independent test: UniverSeg

- Type: real medical independent test experiment; positive slices only.
- Official model commit: `833a0c34c65e38d675e21bd48ddec6797cc03259`.
- Checkpoint SHA-256: `62C98C48C08BC05F84ED19187844D5EB7E6B7A48D2F690F2033FD8DE04543884`.
- Split: fixed seed `20261124`; test query contains 3 patients and 59 Exudate-positive slices.
- Experiment seed: `20261125`; nested 1/3/5/10 support image-mask pairs from 1/3/5/10 distinct Support Pool patients.
- Input/threshold: 128 × 128, sigmoid threshold 0.5, restored and evaluated at 512 × 512.
- Training: none; no query/test mask is used for support selection or model input.
- HD95: four-connected inner boundary, spacing `(1,1)`, unit pixel; both-empty 0, exactly-one-empty image diagonal.
- Timing excludes model loading, disk I/O, prediction saving, and HD95 post-processing.
- Private output: `<PRIVATE_OUTPUT_DIR>`; predictions, per-slice rows, support identities, and patient identities are Git-ignored.

| Shot | Support patients | Slice Dice | Patient Dice | IoU | HD95 px | Precision | Recall | Mean model s/slice | Peak VRAM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.2038 | 0.2072 | 0.1190 | 64.56 | 0.2710 | 0.1931 | 0.0163 | 70.4 |
| 3 | 3 | 0.3801 | 0.3969 | 0.2567 | 63.95 | 0.4214 | 0.3977 | 0.0543 | 174.6 |
| 5 | 5 | 0.4190 | 0.4375 | 0.2887 | 64.45 | 0.4762 | 0.4226 | 0.0405 | 278.9 |
| 10 | 10 | 0.4932 | 0.5070 | 0.3441 | 50.56 | 0.4944 | 0.5526 | 0.0207 | 1061.2 |

Timing differences between shot counts are noisy single-run measurements and are not used to claim scaling behaviour.

## 2026-11-29 — Independent test: ProtoMedSAM official confidence CCA

- Type: real medical independent test experiment; positive slices only.
- ProtoSAM source: commit `64868c909668aac9ad517f7192a2712e88268e8f`, GPL-3.0.
- DINOv2 source revision/model: `7764ea0`, ViT-L/14; checkpoint SHA-256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`.
- MedSAM source/checkpoint: commit `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`; MD5 `3bb6db55bd0c9ca30b61248bca72f8d6`; SHA-256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`.
- Split/seed: fixed 3-patient, 59-slice test query; support seed `20261125`; one support image-mask pair from one Support Pool patient.
- Protocol: DINOv2 672 × 672; ALP 8 × 8 `gridconv+`; threshold 0.5; probability-mass confidence CCA keeps one component; MedSAM 1024 × 1024.
- Leakage control: runtime manifest isolation check passes; query truth is read only after all coarse and refined predictions complete.
- HD95 and timing rules: same as the UniverSeg test entry.
- Private output: `<PRIVATE_OUTPUT_DIR>`; masks, per-slice metrics, figures, support identity, and patient identities are Git-ignored.

| Stage | Slice Dice | Patient Dice | IoU | HD95 px | Precision | Recall | Model runtime total | Peak allocated VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prototype coarse | 0.3728 | 0.3815 | 0.2423 | 73.45 | 0.3868 | 0.3946 | 16.61 s | 1297.3 MiB |
| MedSAM refined | 0.3949 | 0.4060 | 0.2666 | 79.05 | 0.4302 | 0.4020 | 12.54 s | 2792.6 MiB |

- Mean Dice delta: +0.0221; 34/59 improved, 24/59 degraded, 1/59 tied.
- Mean HD95 delta: +5.60 px (worse); 15/59 improved and 44/59 degraded.
- Refined patient Dice range across the three anonymous test patients: 0.2883–0.5831.
- Representative private review: one complete localization failure; one 0.263→0.127 degradation; one 0.250→0.499 improvement; one 0.629→0.757 high-performing case.
- Target-area/refined-Dice Spearman correlation: 0.598. This exploratory association suggests smaller regions are harder but does not establish causality.

## 2026-11-29 — Independent test: MedSAM ground-truth box control

- Type: prompted segmentation control, **not automatic segmentation and not few-shot inference**.
- Query set: the same 3 patients and 59 positive test slices.
- Prompt: one tight box enclosing the complete query GT mask; zero box perturbation.
- Output metadata explicitly records `uses_query_ground_truth=true`, `automatic_segmentation=false`, and `Ground-truth Box Prompt (Oracle Prompt)`.
- Model/checkpoint, threshold, HD95, timing, and private-output handling match the ProtoMedSAM entry.

| Dice | Patient Dice | IoU | HD95 px | Precision | Recall | Mean model s/slice | Peak VRAM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6561 | 0.6634 | 0.5066 | 35.44 | 0.5561 | 0.8472 | 0.2236 | 2769.1 |

Interpretation: MedSAM has substantial headroom when query localization is supplied by GT. This supports automatic prompt localization as a major current bottleneck, but the Oracle row is not a fair automatic-method comparison.

## 2026-12-06 — ALP threshold ablation code-validation checkpoint

- Scope: implementation and synthetic tests only; not a medical-image performance experiment.
- Added configurable ALP local foreground coverage thresholds 0.80, 0.90, and 0.95 with 0.95 as the backward-compatible default.
- Read-only protocol verification confirmed that seed `20261125` reproduces the existing support selection and ordered 50-slice Validation query set.
- Synthetic checks covered threshold propagation, default compatibility, invalid values, local prototype counts, fixed background selection, non-overwriting output, prediction-mask alignment, and end-to-end report generation.
- Verification result: Python compile succeeded; both CLI help commands succeeded; all 38 unit tests passed.
- Status at this checkpoint before later approval: full GPU Validation was **not run**, and no ablation metric or preferred threshold was claimed.

## 2026-12-06 — ALP foreground coverage threshold real Validation

- Authorization: complete GPU Validation explicitly approved after the code-only checkpoint.
- Order: 0.80, then 0.90, then 0.95.
- Protocol: fixed one-shot support, seed `20261125`, same 50 positive Validation queries in the same order, DINOv2 ViT-L/14, ALP 8 × 8 grid, official single-region confidence CCA, MedSAM ViT-B refinement.
- Query GT was read only after coarse and refined predictions completed. Test Query was not run.
- Completeness: each threshold produced 50 metric rows, 50 coarse masks, and 50 refined masks; all protocol invariants passed.

| Threshold | Local FG prototypes | Coarse Dice | Refined Dice | Patient Dice | IoU | Precision | Recall | Wall time s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 0.00 | 0.3680 | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 | 87.885 |
| 0.90 | 0.00 | 0.3680 | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 | 90.356 |
| 0.95 | 0.00 | 0.3680 | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 | 86.673 |

- All per-slice metric vectors and all coarse/refined masks were identical across thresholds. The 0.95 output also matched the historical baseline masks and aggregate metrics exactly.
- Interpretation: no threshold is empirically better in this experiment. All three thresholds trigger the same global-prototype fallback because no local foreground grid cell exceeds even 0.80 coverage.
- Conservative decision: retain the original 0.95 baseline for continuity, not because it has higher segmentation performance.
- Visual verification: 159 generated PNG files decoded successfully; representative cases and the main metric charts were manually inspected.

## 2026-12-06 — Fixed-support ALP coverage diagnostic

- Type: read-only diagnostic; no model inference and no Test access.
- DINO feature-mask resolution:48×48 from672×672 input and ViT-L/14 patches.
- Current adapter 8 × 8 grid (6 × 6 pooling): maximum coverage 0.6944; local prototype counts at strict 0.80/0.90/0.95 are 0/0/0.
- Hypothetical14×14 adaptive grid from the48×48 mask: maximum0.9375; counts at strict0.80/0.90/0.95 are1/1/0.
- Pinned ProtoSAM validation configuration (2×2 pooling,24×24 grid): maximum1.0; counts at strict0.80/0.90/0.95 are4/4/4.
- Evidence: pinned validation passes `isval=True, val_wsize=2`; the prototype module pools the support mask with that window during validation.
- Decision boundary: do not interpret the zero-prototype threshold ablation as evidence for lowering the official threshold. First correct and verify the pooling configuration on Validation only.

## 2026-12-06 — ALP official Validation pooling alignment

- Type: implementation-alignment experiment on the fixed positive `validation_query`; not an independent Test experiment.
- Only intended implementation change: Support Prototype Pooling from historical 6×6→8×8 to pinned Validation `val_wsize=2`→24×24.
- Fixed conditions: one support image-mask pair, seed `20261125`, threshold 0.95, strict `>`, same ordered 50 queries, DINOv2 ViT-L/14, MedSAM ViT-B, official confidence CCA, no training.
- Fixed Support audit: 4 local foreground prototypes + 1 unchanged global foreground prototype; 554 local background prototypes. Historical baseline had 0 local foreground and 58 local background prototypes.
- Completeness: one-query smoke passed; full run produced 50 metric rows, 50 coarse masks, and 50 refined masks. Support identity and query membership/order match the historical run. Test Query was not executed.

| Implementation | Pooling | Local FG | Coarse Dice | Refined Dice | Patient Dice | IoU | Precision | Recall | DINO+MedSAM s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical adapter | 6×6→8×8 | 0 | 0.367986 | 0.408702 | 0.377335 | 0.288107 | 0.435190 | 0.451134 | 28.775 |
| Pinned Validation alignment | 2×2→24×24 | 4 | 0.131226 | 0.154902 | 0.143522 | 0.094079 | 0.329396 | 0.123343 | 27.964 |

- Per-query refined Dice: 3 improved, 44 degraded, 3 unchanged. Every coarse and refined mask changed at least one pixel.
- Timing is the recorded sum of per-query DINO and MedSAM model stages, excluding loading, I/O, metrics, and report generation.
- Claim boundary: this establishes alignment of the local Support pooling path only, not complete ProtoSAM reproduction.
- Decision: report the decrease without tuning and stop ALP threshold/window/shot exploration. The historical 59-slice Test remains locked and was not rerun.

## 2026-12-06 — Original ProtoMedSAM N=5 Support sensitivity Validation

- Type: five independent training-free one-shot Validation runs; not multi-shot inference and not Test.
- Fixed configuration: threshold 0.95, strict `>`, `legacy_grid` 6×6→8×8, original global fallback, DINOv2 ViT-L/14, MedSAM ViT-B, official confidence CCA, 50 positive Validation queries in an identical order.
- Support seeds: `20261125`–`20261129`; five distinct support images from four support patients.
- Completeness: five successes, zero failures; every round produced 50 combined metric rows, 50 coarse masks, and 50 refined masks. Local foreground prototype count was zero in every round.

| Run | Refined Mean Dice | Patient Mean Dice | Status |
| ---: | ---: | ---: | --- |
| 1 | 0.408702 | 0.377335 | success |
| 2 | 0.529959 | 0.485031 | success |
| 3 | 0.432812 | 0.389763 | success |
| 4 | 0.316717 | 0.282986 | success |
| 5 | 0.404979 | 0.389238 | success |

- Across-support arithmetic mean: 0.418634.
- Sample SD (`ddof=1`): 0.076266.
- Minimum/maximum/range: 0.316717 / 0.529959 / 0.213241.
- Interpretation: the historical ProtoMedSAM one-shot pipeline is materially sensitive to which single support image is sampled under this fixed Validation protocol. The SD is across five support draws, not across the 50 query slices.
- Test Query and Test GT were not accessed. No algorithm parameter was changed in response to any round.
