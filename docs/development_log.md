# Development log

## 2026-11-24 — Phase 1 started

### Completed

- Read the project launch instructions and applied the user override from 15 days to 10 days.
- Inspected the workspace: it was empty and not a Git repository.
- Detected hardware with registry, Windows API, drive queries, and `nvidia-smi`.
- Detected installed development tools and tested the current PyTorch import.
- Established the project directory structure, privacy rules, Git exclusions, ten-day plan, and initial documentation.
- Completed an initial source-backed literature and official-repository screening pass.
- Added nine verified literature records to the structured paper table and checked that all 28 columns parse consistently, IDs are unique, and required title/status fields are populated.
- Compared U-Net, MedSAM, UniverSeg, nnU-Net, SAM, SAM 2, and SAMed against the local hardware and ten-day constraint.
- Installed uv 0.13.9, installed CPython 3.10.22, and created a working project-local `.venv`.
- Added an executable environment-report utility and a standard-library unit test.
- Installed PyTorch 2.8.0+cu129 and torchvision 0.23.0+cu129 from the official CUDA 12.9 wheel index.
- Verified CUDA availability, RTX 5060 detection, compute capability 12.0, and a finite 1024 × 1024 GPU matrix multiplication.
- Installed GitHub CLI 2.105.0, then stopped its broad OAuth flow at the user's request.
- Configured repository-scoped authentication through Git Credential Manager using a fine-grained token restricted by the user to `haorannii/PanFluid-SAM`.
- Verified the exact remote as a new personal repository: owner `haorannii`, private visibility, default branch `main`, and `Fork=False`.
- Completed the first push to `https://github.com/haorannii/PanFluid-SAM` while preserving the full local commit history.
- Adopted a two-environment compute strategy: verified local development plus optional professor-provided GPU resources whose specifications remain unknown.

### Verified findings

- CPU: Intel Core i9-14900HX.
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU with 8151 MiB memory.
- RAM: 15.73 GiB total.
- Git is installed and has a global identity.
- GitHub CLI 2.105.0 and uv 0.13.9 are installed; Conda is not installed.
- System Python 3.14.3 is unsuitable because its PyTorch import fails with a missing `_multiprocessing` module.

### Initial research decision

- Core stack: compact 2D U-Net baseline, prompted MedSAM inference with constrained fine-tuning, and UniverSeg in-context few-shot inference.
- Secondary option: 2D nnU-Net if preprocessing and time allow.
- Direct task anchor: the 2026 multicenter automated PPC-volumetry study; its implementation is not currently reproducible from verified public code.

### In progress

- Validate the Phase 2 preprocessing pipeline against the real dataset after its local path, exact label names, and patient/slice naming rules are supplied.
- Install and smoke-test only the selected model-specific libraries; do not download all candidate repositories or weights.

## 2026-11-24 — Phase 2 preprocessing implementation

### Completed

- Added portable YAML configuration loading with no machine-specific paths in Python source.
- Added read-only LabelMe dataset auditing for image/JSON pairing, labels, shapes, invalid files, empty annotations, size mismatches, duplicate-image hashes, and optional patient-ID parsing.
- Added explicit-label rasterization for polygon, rectangle, and circle annotations, including multiple disconnected regions.
- Added lossless PNG mask output and optional overlay generation for manual quality control.
- Added thin command-line entry points and generic synthetic unit tests that contain no patient data and are not treated as experimental evidence.
- Pinned direct Phase 2 dependencies (`Pillow` and `PyYAML`) for reproducibility.

### Blockers and decisions needed

- Final binary target-mask construction is blocked on medical confirmation of eight observed LabelMe label meanings and merge/exclusion rules.
- Professor-provided GPU specifications, server operating environment, storage, and access method remain unknown.
- The spreadsheet artifact runtime was unavailable when validating `research/papers.csv`; a standards-based CSV parse check succeeded instead (9 rows, 28 columns, 9 unique IDs, no missing titles or verification statuses).

## 2026-11-24 — Few-shot/SAM research direction revision

### Completed

- Made SAM-based few-shot learning and data-efficient fine-tuning the permanent core research direction; reclassified U-Net as a necessary baseline only.
- Audited the private real dataset without modifying source files: 18 patient folders, 395 images, 392 JSON files, 392 complete pairs, and 1,237 polygon annotations.
- Preserved all eight observed labels as distinct technical classes and converted all 392 paired annotations successfully; no label was skipped and no conversion failed.
- Verified source immutability by comparing SHA-256 hashes and the source file set before and after conversion.
- Read the private audit workbook through a read-only spreadsheet workflow and confirmed 18 patient records, nine annotators, and seven folder/workbook naming mismatches.
- Implemented and tested leakage-safe patient-level splitting with nested 1/3/5/10/all training-patient subsets.
- Generated the ignored private split manifest with seed `20261124`: 12 train, 3 validation, and 3 test patients; pairwise overlap is zero.
- Installed UniverSeg from official commit `833a0c34c65e38d675e21bd48ddec6797cc03259` and loaded the official research-use pretrained weight.
- Completed synthetic CUDA smoke tests for both uninitialized and pretrained UniverSeg; official pretrained forward inference succeeded.
- Verified MedSAM official commit `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`. Source installation remains incomplete because of a slow/resetting GitHub connection; no MedSAM inference is claimed.

### Current blockers

- The eight annotation labels require a medical merge/exclusion decision before any binary fluid-segmentation training or metric calculation.
- Visual overlay sampling remains required after the final target-mask rule is fixed.
- MedSAM source/checkpoint acquisition must resume through a more stable network path; the partial source archive is local and ignored.

## 2026-11-25 — Training-free few-shot core and real validation experiment

### Completed

- Replaced the active fine-tuning/U-Net plan with ProtoMedSAM as the P0 SAM-based one-shot method, UniverSeg as the non-SAM control, and original ProtoSAM/coarse-mask ablation as P1 controls.
- Audited official ProtoSAM commit `64868c909668aac9ad517f7192a2712e88268e8f`, license GPL-3.0, and source archive SHA-256.
- Confirmed the repository contains a real `ProtoMedSAM` implementation using DINOv2 ViT-L/14, ALP prototype matching, connected-component boxes, and MedSAM ViT-B.
- Identified two experiment risks: official CCA retains only one component, and a separate analysis helper can use query ground truth to select a best mask. Formal inference will disable both behaviours.
- Implemented explicit semantic-label policy loading, raw-label patient/image/polygon/area statistics, pairwise overlap measurement, and independent binary masks.
- Processed all 392 paired images into private pancreas and Exudate masks plus overlays; no source file was changed.
- Generated stable P001–P018 identifiers and a private patient classification table. Eleven review-workbook mappings are uniquely verified and seven remain Pending.
- Kept the seed `20261124` patient split fixed and renamed the 12-patient training group to Support Pool.
- Implemented binary metrics, patient-diverse reproducible support sampling, real UniverSeg inference, original-space evaluation, private predictions, a shot curve, and failure-case figures.
- Ran real nested-support UniverSeg 1/3/5/10-shot validation on 50 positive slices from three validation patients. The final 10-shot slice Dice was 0.5329 and patient-level Dice was 0.4832.
- Retained resumable ignored partial files for official DINOv2 (87.6%) and MedSAM (15.0%) checkpoints. Neither partial file is treated as a usable checkpoint.
- Created local commit `fd09815` after an explicit staged-file and credential-pattern audit; GitHub push remained pending because `github.com:443` first returned no data and then reset the connection during protected retries.

### Remaining

- Medical confirmation of the provisional aliases, `气泡`, and true-negative protocol.
- Manual resolution of seven Pending directory/workbook mappings.
- Completion and checksum verification of DINOv2 and MedSAM weights.
- ProtoMedSAM Windows runtime smoke test and real one-shot CT experiment.
- Coarse-versus-refined and SAM-versus-MedSAM comparisons.

## 2026-11-25 — GitHub synchronization recovery

- Retried the exact permitted remote `https://github.com/haorannii/PanFluid-SAM.git` after earlier HTTPS timeouts and connection resets.
- Push succeeded: `c129318..a2050f2 main -> main`.
- Verified `refs/heads/main` by read-only remote query as `a2050f29e59efe182be951a78f29f7225448ddef`.
- Verified local `HEAD`, local `origin/main`, and remote `main` were identical after the push.
- Conclusion: the earlier failures were transient GitHub HTTPS connectivity failures. The stored fine-grained credential, repository write permission, remote URL, and branch configuration all worked without modification.

## 2026-11-28 — ProtoMedSAM deployment and real one-shot validation

### Completed

- Completed the official DINOv2 ViT-L/14 and MedSAM ViT-B checkpoint downloads and verified exact file sizes and cryptographic hashes. The MedSAM MD5 matches the official value.
- Kept the working PyTorch 2.8.0+cu129 environment unchanged; the incompatible official PyTorch 2.0.1/Linux requirements were not installed.
- Added a portable ProtoMedSAM adapter that loads pinned local DINOv2 source, reproduces ALP `gridconv+` prototype matching, derives boxes only from coarse predictions, and refines every selected box with MedSAM.
- Added explicit handling for all connected components and the official confidence-based single-component CCA policy.
- Completed a synthetic GPU smoke test: DINO output was finite at `1 × 1024 × 48 × 48`; MedSAM returned a finite 512 × 512 mask.
- Completed a real one-query end-to-end smoke test before the full validation run.
- Ran 50 real positive validation queries with the exact same one-shot support budget used by the UniverSeg 1-shot comparison. Query truth was used only after prediction for metrics.
- Produced and inspected private coarse/refined masks, per-slice CSV metrics, summaries, and failure-case figures. They remain Git-ignored.
- Added connected-component and prototype-matching unit tests; the full suite now contains 22 passing tests.

### Main observation

Official confidence CCA achieved coarse/refined slice Dice 0.3680/0.4087. MedSAM improved mean Dice by 0.0407, but 21 of 50 slices degraded and 3 tied. The weak validation patient and reviewed failures indicate upstream prototype localization and support/query appearance mismatch remain important limitations.

### Remaining

- Medical confirmation of provisional label aliases, `气泡`, and true-negative semantics.
- Original ProtoSAM/SAM control under the same one-shot protocol.
- Protocol lock before a single independent test-set evaluation.

## 2026-11-29 — Session 005 ProtoMedSAM performance validation

### Completed

- Recovered the exact clean baseline `34dc38f8632a876be8c3e4c7a8390aec7674d6cd` and confirmed the only remote is the permitted private personal repository.
- Revalidated the local RTX 5060 / PyTorch 2.8.0+cu129 environment and checksum-verified DINOv2 ViT-L/14 and MedSAM ViT-B assets.
- Compared the project ALP implementation with pinned ProtoSAM source: local/global prototype construction, cosine aggregation, and probability-mass confidence CCA match the upstream code path.
- Added runtime manifest validation that rejects patient or image assignments spanning multiple dataset splits.
- Refactored ProtoMedSAM so query truth is not read until DINO coarse prediction and MedSAM refinement are both complete.
- Added exact 2D HD95 without a new dependency. Because verified spatial spacing is unavailable, the result is explicitly pixels; four-connected inner surfaces and a finite empty-mask penalty are fixed and tested.
- Added an explicit query-split CLI to UniverSeg and ProtoMedSAM and a MedSAM ViT-B `Ground-truth Box Prompt (Oracle Prompt)` control that cannot be mistaken for automatic segmentation.
- Expanded the synthetic suite from 22 to 30 tests, including support-mask influence, patient leakage rejection, Oracle box generation, and HD95 agreement with brute-force distances.
- Completed real validation smoke tests before the independent test evaluation.
- Ran the fixed independent positive-slice test protocol once: 3 patients and 59 slices, without using test results to select support, threshold, CCA, or prompts.
- Generated and manually inspected private representative-case panels. Source images contain burned-in identifiers, so all figures remain local and Git-ignored.

### Main result

- ProtoMedSAM official CCA achieved slice Dice 0.3949 and patient-mean Dice 0.4060, compared with 0.2038/0.2072 for equal-budget UniverSeg 1-shot.
- UniverSeg 10-shot achieved 0.4932/0.5070 and is stronger with ten support images from ten support patients; this is not an equal-shot comparison.
- MedSAM refinement improved prototype coarse mean Dice by 0.0221 but worsened HD95 by 5.60 pixels; improvement was not slice-wise consistent.
- Oracle MedSAM achieved Dice 0.6561 using query-GT boxes. This is evidence about prompt-localization headroom, not an automatic-segmentation result.

### Remaining

- Medical confirmation of provisional Exudate aliases, `气泡`, and true-negative semantics.
- Preserve test-set closure: all further tuning and failure-driven changes must use support/validation data only.
- Original ProtoSAM/SAM control remains unavailable until an exact licensed checkpoint is locally verified.

## 2026-12-06 — ALP foreground coverage threshold ablation implementation

### Completed

- Audited the active ProtoMedSAM source and confirmed that the original ALP coverage threshold is `0.95`, uses strict `>`, builds local foreground/background prototypes from pooled support regions, always adds one mask-weighted global foreground prototype, and falls back to that global prototype when no local foreground prototype qualifies.
- Added `--alp-foreground-coverage-threshold` with a default of `0.95`, finite `(0, 1]` validation, and verified propagation into local foreground prototype selection.
- Kept the background local-prototype threshold fixed at `0.95`; global-prototype construction, fallback, DINOv2, official confidence CCA, MedSAM refinement, one-shot sampling, and query-GT isolation are unchanged.
- Added non-overwriting result directories, canonical coarse/refined prediction folders, per-query combined metrics, local foreground prototype counts, and explicit threshold metadata.
- Added a completed-run validator and report generator for three threshold directories. It rejects support, seed, query order/membership, split, CCA, query-count, or prediction-completeness mismatches before producing CSV, PNG charts, all-query native-resolution overlays, representative cases, and Chinese reports.
- Added private visualization outputs to `.gitignore`.
- Verified by read-only comparison that seed `20261125` still reproduces the original validation support and the same ordered 50-query set.
- Ran Python bytecode compilation, both CLI help checks, and the complete synthetic suite: 38 tests passed.

### Approved real Validation execution

- After explicit user approval, ran thresholds 0.80, 0.90, and 0.95 in that order on the fixed 50-slice Validation Query set with the original support, seed `20261125`, and official single-region confidence CCA.
- Every run produced 50 metric rows, 50 coarse masks, and 50 refined masks. Support identity, query membership/order, model configuration, and query-GT isolation matched across all runs.
- All three thresholds selected zero local foreground prototypes and therefore used the unchanged global-prototype fallback. All per-slice metrics and all coarse/refined masks were identical across thresholds by SHA-256 comparison.
- Aggregate refined Dice/Patient Dice/IoU/precision/recall were 0.4087/0.3773/0.2881/0.4352/0.4511 for every threshold. Coarse Dice was 0.3680 for every threshold.
- End-to-end wall times were 87.885/90.356/86.673 seconds for thresholds 0.80/0.90/0.95. DINO and MedSAM peak allocated memory remained approximately 1297.3 and 2791.4 MiB.
- Generated and inspected all 50 refined comparisons, all 50 coarse comparisons, representative cases, six metric charts, comparison tables, execution timings, and the Chinese report. All 159 PNG files passed decode verification.
- No Test inference, source-data mutation, checkpoint change, commit, or push was performed.

### Support-mask coverage diagnostic

- Audited the fixed support mask at the exact DINO feature resolution. Input 672 with DINOv2 ViT-L/14 produces a 48 × 48 patch-token map; `14` is the patch size, not a 14 × 14 runtime grid.
- Current adapter: 6 × 6 non-overlapping pooling produces an 8 × 8 coverage grid. Maximum foreground coverage is 0.6944, so thresholds 0.80/0.90/0.95 select zero local foreground prototypes.
- Requested hypothetical 14 × 14 adaptive mapping from the 48 × 48 feature mask has maximum coverage 0.9375; strict thresholds 0.80 and 0.90 select one cell, while 0.95 selects none. Direct native-mask adaptive pooling gives a different maximum (0.6615), demonstrating that the mapping definition matters.
- Pinned ProtoSAM `validation_protosam.py` passes `isval=True` and `val_wsize=2`; `alpmodule.py` then uses 2 × 2 average pooling. On the 48 × 48 feature mask this yields a 24 × 24 grid with four cells at coverage 1.0, so the original 0.95 threshold selects four local prototypes.
- Conclusion: the zero-prototype ablation is primarily explained by a pooling-configuration mismatch in the current adapter, not evidence that the official 0.95 threshold must be lowered. The unrelated `sliding_window_confidence_segmentation` helper processes query confidence and is disabled by default.
- No source code or model result was changed during this read-only diagnostic. Coverage matrices, CSV files, heatmaps, and a JSON summary were saved under the existing private ablation result tree.

## 2026-12-06 — ALP Support Prototype Pooling alignment and closure

### Completed

- Added explicit `official_validation` and `legacy_grid` pooling modes. The alignment experiment explicitly selected pinned ProtoSAM Validation `val_wsize=2`; after that experiment was closed, the current default was restored to the Original Baseline: threshold 0.95 with `legacy_grid`, an 8×8 prototype grid, and a 6×6 pooling window on 48×48 DINO features. `official_validation` remains available only when explicitly selected.
- Kept threshold 0.95, strict `>`, one-shot sampling, global prototype formula, fallback, background threshold, DINOv2/MedSAM weights, and official confidence CCA unchanged.
- Verified the fixed real Support produces four local foreground prototypes, five total foreground prototypes including global, and 554 local background prototypes in the aligned path. The legacy path still produces zero local foreground prototypes.
- Added tests for 2×2→24×24 behavior, strict-threshold fallback, local-prototype participation in query logits, and legacy 6×6 reproducibility. Full `unittest` discovery passed 41 tests.
- Completed a one-query GPU smoke and then one authorized 50-query Validation run. No Test query was run.
- Generated before/after CSVs, three metric charts, 50 combined CT panels, 50 coarse panels, 50 refined panels, representative cases, a Markdown homepage, and a full Chinese report. A representative panel was visually inspected.

### Result and decision

- Historical 6×6: Local FG 0, Coarse Dice 0.3680, Refined Dice 0.4087, Patient Dice 0.3773.
- Official 2×2 alignment: Local FG 4, Coarse Dice 0.1312, Refined Dice 0.1549, Patient Dice 0.1435.
- Refined per-query Dice improved on 3/50, degraded on 44/50, and tied on 3/50; all 50 coarse and refined masks changed at least one pixel.
- The result is retained without tuning. ALP threshold, pooling-window, and shot exploration is now closed pending a new user research decision.
- No source medical data, annotation, split, checkpoint, historical result, Git commit, or remote was modified.

## 2026-12-06 — Original ProtoMedSAM N=5 Support Validation

- Restored and explicitly selected the historical baseline configuration: threshold 0.95, `legacy_grid`, 6×6 pooling, 8×8 grid, one-shot support, official confidence CCA, and unchanged MedSAM refinement.
- Ran the five predeclared support seeds `20261125`–`20261129` on the same ordered 50-slice positive Validation Query set. Each seed selected one support image-mask pair independently; this was five one-shot runs, not a five-shot input.
- All five runs completed successfully with 50 metric rows, 50 coarse masks, and 50 refined masks per round. Query membership/order and model configuration matched across all rounds; Test was not run.
- Refined mean Dice across support draws was 0.418634 ± 0.076266 sample SD, with minimum 0.316717, maximum 0.529959, and range 0.213241.
- Five distinct support CTs from four distinct support patients were used. All five supports produced zero local foreground prototypes under the historical 6×6 grid and therefore used the original global foreground fallback.
- The observed spread is direct evidence of support-selection sensitivity in this fixed Validation protocol. It is not a Test result or a confidence interval over query slices.
- No code, configuration, split, weight, source medical data, historical output, Git commit, or remote was changed during the experiment.
