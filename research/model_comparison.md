# Few-shot model comparison

Assessment updated: 2026-11-25. Hardware basis: RTX 5060 Laptop GPU with 8 GB VRAM and 15.73 GB RAM.

The active research scope is training-free few-shot medical segmentation. Conventional U-Net/nnU-Net training, task-specific MedSAM fine-tuning, LoRA, PEFT, and full-parameter fine-tuning are retained only as historical background.

| Candidate | Active role | Few-shot mechanism | Task-specific update | Verified assets | Main risk | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| ProtoMedSAM | P0 SAM-based core | DINOv2 + ALP prototypes generate coarse mask and automatic boxes for MedSAM | No by default | Official code commit audited; MedSAM/DINOv2 sources verified | Two large checkpoints; Windows compatibility; single-component CCA | **Selected core** |
| UniverSeg | P0 non-SAM control | Query conditioned on support images and masks through CrossBlocks | No | Official commit/weight verified; real validation run complete | 128 × 128 may lose small lesions | **Selected control** |
| ProtoSAM (SAM) | P1 control | Same prototype-generated automatic prompt, original SAM refinement | No by default | Official code audited | ViT-H weight/VRAM; natural-image domain gap | **SAM vs MedSAM comparison** |
| Prototype coarse mask | P1 ablation | DINOv2/ALP prototype matching without SAM | No by default | Official code path audited | Coarse boundaries; connected-component policy | **Required ablation** |
| ProtoSAM multi-shot | P2 adaptation | Aggregate more than one support pair | No in proposed adaptation | Generic code structures exist, but official evidence is one-shot | Must not be presented as official validated method | Only after one-shot |
| CAT-Net | Deferred | Episodic cross masked-attention | Yes | Official code exists | Training and adaptation cost | Not active |
| SAMed/LoRA | Out of scope | Parameter-efficient task adaptation | Yes | Official implementation exists | Not training-free few-shot | Preserve history only |
| U-Net/nnU-Net | Out of scope | Conventional supervised learning | Yes | Mature frameworks | Does not answer active question | No training this phase |

## Why ProtoMedSAM

The [ProtoSAM paper](https://arxiv.org/abs/2407.07042) defines 1-way 1-shot as one support image-mask pair. DINOv2 ViT-L/14 extracts support/query feature maps; Adaptive Local Prototype Pooling forms local and global foreground/background prototypes; cosine similarity creates a coarse query mask; connected components produce automatic prompts; SAM or MedSAM produces the final mask. The default method requires no foundation-model fine-tuning.

The [official repository](https://github.com/levayz/ProtoSAM) contains `models/ProtoMedSAM.py` and a `protosam_sam_ver=medsam` configuration. MedSAM uses ViT-B and box prompts. This directly supports the project’s question without inventing a custom architecture.

## Official-method boundary

- Paper and primary configuration: 1-way 1-shot, image-level shot.
- Inference resolution: 672 × 672 for the DINOv2/ALP stage; SAM/MedSAM uses 1024 input.
- Default encoder: DINOv2 ViT-L/14.
- ProtoSAM: SAM ViT-H by default; ProtoSAM-base and ProtoMedSAM: ViT-B.
- Optional encoder fine-tuning exists in the paper but is not part of the active plan.
- 3/5-shot ProtoSAM would be a PanFluid-SAM extension, not an official reproduced result.

## Connected-component decision

The paper ranks connected components and retains only the most confident one. Official `do_cca=True` implements this single-component rule. Exudate may be discontinuous, so the first task adapter will use `do_cca=False` and create a box for each coarse component. The official single-component setting remains a matched ablation.

## Fair-comparison rules

1. Support comes only from Support Pool patients.
2. Query ground truth is never a prompt or mask-selection input.
3. Coarse and refined predictions use the same support/query episode.
4. Report image shots and independent support-patient count.
5. Report input size, CCA policy, number of automatic boxes, runtime, and peak VRAM.
6. Test Query remains untouched until the validation protocol is locked.
7. Do not call training-free inference fine-tuning.
