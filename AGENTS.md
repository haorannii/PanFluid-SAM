# PanFluid-SAM agent rules

These rules apply to all work in this repository.

## Scope and communication

- Use `PanFluid-SAM` as the project name.
- Communicate with the user in Chinese. Prefer English for code identifiers, filenames, and Git commit messages.
- Read `AGENTS.md`, `README.md`, and `docs/development_log.md` before starting a new development phase.
- Explain completed work, why it was needed, observed results, and the next step at each major checkpoint.
- The active delivery cycle is **10 days**, not 15 days. Project content and objectives are unchanged.
- The permanent core research question is: **How can SAM-based few-shot learning and data-efficient fine-tuning alleviate the shortage of annotated medical images for peripancreatic fluid segmentation?**
- Few-shot learning and small-data adaptation of pretrained SAM/MedSAM are the research core. U-Net is a necessary supervised baseline, not the main contribution.

## Evidence and research integrity

- Never invent papers, DOI values, links, repositories, weights, licenses, dataset facts, or experimental results.
- Mark unverified information as `Unverified` or `Unknown`.
- Distinguish pancreas segmentation from peripancreatic fluid segmentation.
- Distinguish few-shot learning, transfer learning, fine-tuning, zero-shot inference, in-context segmentation, and parameter-efficient fine-tuning.
- Do not call a method few-shot merely because it is trained on a small dataset. Label low-data supervised learning, support/query inference, transfer learning, fine-tuning, meta-learning, and augmentation accurately.
- Describe an experiment as completed only after it has actually run and its outputs have been inspected.
- Record important technical decisions and their evidence in project documentation.

## Medical data safety

- Never modify or delete source medical data.
- Never upload patient CT images, annotations, identifiers, metadata, predictions, or derived private artifacts to external services without explicit authorization.
- Treat `data/`, patient-level split files, private predictions, embeddings, and trained checkpoints as sensitive by default.
- BMP intensity must not be described as Hounsfield Units without verified DICOM/HU provenance.
- Do not claim patient-level volumetry without required spatial metadata and complete consecutive slices.

## Experimental rigor

- Split datasets at patient level. Never randomly split slices across train, validation, and test sets.
- Do not use test data for training, support-set selection, hyperparameter selection, or prompt development.
- Label prompts derived from ground-truth test masks as `Ground-truth Box Prompt` or `Oracle Prompt`; do not describe them as automatic segmentation.
- Define empty-mask metric behavior and report patient-level results in addition to slice-level results.
- Fix and record random seeds, environment versions, data splits, and experiment configurations.
- Run a small smoke test before a long training job.
- For trainable models, record training-patient count, slice count, mask count, trainable parameters, runtime, peak GPU memory, Dice, IoU, precision, recall, and patient-level metrics.
- Use fixed validation and test patients across nested 1/3/5/10/all-training-patient comparisons. Record the seed and exact private split manifest.
- For support-set methods, state whether a shot is an image or a patient. Support samples must come only from training patients.
- Apply augmentation only to training data. An augmented slice is never a new independent patient.

## Engineering workflow

- Preserve existing work and unrelated user changes.
- Use reusable modules under `src/` and thin entry points under `scripts/`.
- Never hardcode Windows or machine-specific absolute paths in Python source. Use `pathlib`, command-line arguments, environment variables, and versioned YAML configuration templates.
- Keep code portable across Windows local development and Linux GPU servers.
- Training entry points must allow explicit device selection, configurable batch size, mixed precision, checkpoint saving, and resume-from-checkpoint behavior where applicable.
- Keep medical data outside the source repository. GitHub is for code, non-sensitive configuration templates, and approved documentation only.
- Add tests for data transformations, split logic, losses, and metrics where practical.
- Run relevant tests after each major feature.
- Update `docs/development_log.md` and `docs/experiment_log.md` as work progresses.
- At the end of every Codex task, create a new `docs/sessions/YYYY-MM-DD_session_NNN.md` report and update `docs/project_status.md`, `docs/development_log.md`, `docs/technical_notes.md`, `docs/project_plan.md`, and `docs/experiment_log.md` when experiments were involved.
- Session reports committed to Git must exclude patient identifiers, annotator identities, private medical-data paths, images, and private output paths.
- Record third-party source URLs, licenses, and exact commits or releases.
- Do not perform destructive actions, large downloads, or long GPU training without first notifying the user and obtaining confirmation where required.

## Compute environments

- Environment A is the local development machine: Intel Core i9-14900HX, NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM, 15.73 GB RAM, Python 3.10.22, PyTorch 2.8.0+cu129, and verified CUDA support.
- Use Environment A for code development, preprocessing, LabelMe conversion, inference, smoke tests, debugging, small-scale training, evaluation, and visualization.
- Environment B is professor-provided GPU infrastructure. Its GPU model, VRAM, operating system, scheduler, storage, and access method are `Unknown` until verified; never invent or assume them.
- Do not reject a scientifically valuable model solely because Environment A has 8 GB VRAM. Evaluate whether higher-resolution training, fuller SAM/MedSAM fine-tuning, repeated seeds, cross-validation, or hyperparameter search can move to Environment B.
- Any use of Environment B for medical data requires explicit confirmation that school, data-provider, privacy, ethics, access-control, and storage requirements are satisfied.
- Record separate environment manifests and exact commands for local and professor-provided compute.

## Model research priority

- **P0 core:** Few-shot medical image segmentation, SAM-based few-shot learning, MedSAM few-shot fine-tuning, UniverSeg, parameter-efficient fine-tuning, and transfer learning.
- **P1 controls:** U-Net, pretrained MedSAM without task fine-tuning, task-fine-tuned MedSAM, and MedSAM/SAM LoRA or another parameter-efficient adaptation.
- **P2 exploration:** SAMed, LiteMedSAM, MedSAM2, SSL-ALPNet, automatic prompt generation, and newer candidates only when official code, weights, license, and reproducibility are verified.
- Under schedule pressure, reduce model breadth and repeated combinations before sacrificing a SAM parameter-update experiment, a genuine few-shot/in-context experiment, and low-data scaling comparisons.

## Git safety

- The only permitted GitHub destination for this project is the new, independent personal repository `haorannii/PanFluid-SAM` at `https://github.com/haorannii/PanFluid-SAM`.
- The repository owner must be the personal account `haorannii`; visibility must remain `Private`; the default branch must remain `main`.
- Create the remote repository from this existing local project and preserve its complete commit history. Never create it by forking, copying, importing, templating, or modifying another repository.
- Do not associate PanFluid-SAM with any organization, team, classroom, course project, or other repository.
- Never access, inspect, modify, clone, fork, or otherwise operate on `XJTLU-CSI301-Group27` or any repository belonging to that organization.
- Before every push, verify the exact remote URL, owner, private visibility, default branch, staged/tracked files, and medical-data exclusions.
- Prefer authentication and permissions limited to `haorannii/PanFluid-SAM` whenever GitHub supports that scope. Never request a password or a Personal Access Token from the user.
- Review `git status` and staged paths before every commit.
- Never use an unchecked blanket add when sensitive paths may exist.
- Keep commits focused with descriptive English messages.
- Never commit credentials, environment secrets, patient data, private model artifacts, or unauthorized PDFs.
