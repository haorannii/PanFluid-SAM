# PanFluid-SAM agent rules

These rules apply to all work in this repository.

## Scope and communication

- Use `PanFluid-SAM` as the project name.
- Communicate with the user in Chinese. Prefer English for code identifiers, filenames, and Git commit messages.
- Read `AGENTS.md`, `README.md`, and `docs/development_log.md` before starting a new development phase.
- Explain completed work, why it was needed, observed results, and the next step at each major checkpoint.
- The active delivery cycle is **10 days**, not 15 days. Project content and objectives are unchanged.

## Evidence and research integrity

- Never invent papers, DOI values, links, repositories, weights, licenses, dataset facts, or experimental results.
- Mark unverified information as `Unverified` or `Unknown`.
- Distinguish pancreas segmentation from peripancreatic fluid segmentation.
- Distinguish few-shot learning, transfer learning, fine-tuning, zero-shot inference, in-context segmentation, and parameter-efficient fine-tuning.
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

## Engineering workflow

- Preserve existing work and unrelated user changes.
- Use reusable modules under `src/` and thin entry points under `scripts/`.
- Add tests for data transformations, split logic, losses, and metrics where practical.
- Run relevant tests after each major feature.
- Update `docs/development_log.md` and `docs/experiment_log.md` as work progresses.
- Record third-party source URLs, licenses, and exact commits or releases.
- Do not perform destructive actions, large downloads, or long GPU training without first notifying the user and obtaining confirmation where required.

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
