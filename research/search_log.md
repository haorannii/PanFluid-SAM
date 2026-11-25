# Literature search log

Search date: 2026-11-24 (Asia/Shanghai)

## Databases and platforms used

- PubMed and PubMed Central.
- CVF Open Access.
- Nature Communications publisher record.
- arXiv records surfaced for paper verification.
- Official GitHub repositories for MedSAM, UniverSeg, nnU-Net, SAM, SAM 2, SAMed, and Segmentation Models PyTorch.

## Executed query groups

1. `acute pancreatitis peripancreatic fluid CT segmentation deep learning`
2. `acute pancreatitis CT segmentation peripancreatic fluid volume deep learning`
3. `peripancreatic fluid volumetry acute pancreatitis CT`
4. `MedSAM official paper GitHub bowang-lab`
5. `UniverSeg official paper GitHub JJGO ICCV 2023`
6. `nnU-Net official paper GitHub MIC-DKFZ`
7. `SAMed official paper GitHub hitachinsk`
8. Exact-title DOI lookups for the direct acute-pancreatitis studies.
9. Official repository license, weight, and installation lookups.
10. Revised Atlanta Classification primary/authoritative records.

## Screening decisions

- **Include as Tier 1:** work explicitly segmenting or quantifying peripancreatic collections, plus acute-pancreatitis pancreas/edema work with direct methodological relevance.
- **Include as Tier 2:** MedSAM and UniverSeg foundation/few-shot segmentation papers.
- **Include as Tier 3:** reusable segmentation frameworks with official code and relevant licenses.
- **Include as Tier 4:** clinical nomenclature and severity definitions.
- **Exclude from direct evidence:** normal-pancreas-only segmentation, unrelated pancreatic tumors, and severity classifiers without usable segmentation evidence; these may remain background references.

## Access and verification limitations

- The 2026 PPC-volumetry record was verified through PubMed abstract metadata; detailed architecture and code availability remain unknown.
- Some publisher pages and supplements may require institutional access.
- The search did not yet exhaust IEEE Xplore, ScienceDirect, Springer, or Google Scholar citation chains.
- Repository facts are time-sensitive and must be rechecked before integration or download.

## 2026-11-25 targeted verification

- Verified ProtoSAM arXiv HTML and the official repository rather than relying on secondary summaries.
- Confirmed official one-shot definition, DINOv2 large backbone, 672 × 672 inference, optional rather than required encoder fine-tuning, ProtoMedSAM results, and the single-connected-component prompt policy.
- Verified Meta DINOv2 ViT-L/14 official checkpoint endpoint and content length.
- Verified MedSAM Zenodo record DOI, filename, byte size, MD5, license metadata, and official repository relation.
- Fixed ProtoSAM source at commit `64868c909668aac9ad517f7192a2712e88268e8f`.
