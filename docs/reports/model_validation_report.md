# ProtoSAM / ProtoMedSAM 官方实现验证报告

日期：2026-11-25

## 来源身份

- Repository：<https://github.com/levayz/ProtoSAM>
- Default branch：`main`
- 固定 commit：`64868c909668aac9ad517f7192a2712e88268e8f`
- License：GPL-3.0
- 本地源码归档 SHA-256：`4827E86B571AD5C02E580E850B6C7E96948E0B9BA430A8EB47A8917CDA474212`
- 论文：[arXiv:2407.07042](https://arxiv.org/abs/2407.07042)，后续正式发表于 Scientific Reports 2025。

源码以固定 commit 压缩包放在 Git 忽略的 `third_party/`，没有复制 Git 历史，也没有关联任何其他个人或组织仓库。

## 论文与代码一致性

| 项目 | 论文 | 官方代码 | 结论 |
| --- | --- | --- | --- |
| Few-shot 定义 | 1-way 1-shot，k=1 image-mask pair | 默认 `n_support=1`、`task.n_shots=1` | 一致 |
| Encoder | DINOv2 large | `torch.hub.load(..., dinov2_vitl14)` | 一致 |
| Prototype | local + global ALP prototypes | `FG_PROT_MODE=gridconv+` | 一致 |
| Similarity | cosine similarity × 20 | ALP module 使用同一机制 | 一致 |
| Inference size | 672 × 672 | shell 默认 `INPUT_SIZE=672` | 一致 |
| SAM variants | ViT-H；base/MedSAM 用 ViT-B | `sam_h`、`sam_b`、`medsam` | 一致 |
| Foundation-model fine-tuning | 默认不需要；EFT 可选 | `reload_model_path=None`、`finetune_on_support=False` | 一致 |
| MedSAM prompt | bounding box | `ProtoMedSAM` 每个 coarse component 生成 box | 一致 |

## 关键实现发现

1. `models/ProtoMedSAM.py` 是实际实现，不是 README 占位。
2. DINOv2/ALP 先产生 coarse logits；ProtoMedSAM 将 coarse connected components 转为多个 bounding boxes，再调用 MedSAM。
3. 当 `do_cca=False` 时，代码可保留多个 coarse connected components；当 `do_cca=True` 时，`util.utils.cca` 只保留单个最可信 component。
4. 官方论文方法明确先做 CCA 并只考虑最可信 component。对可能多灶、离散的 Exudate，这一假设需要专门消融。
5. `medsam_inference(..., query_label=None)` 的正常 forward 不读取 query truth；但 `segment_all(query_image, query_label)` 会用 ground truth 从多 mask 中选最高 IoU mask。该分析路径不得用于本项目正式推理。
6. 官方验证入口只原生适配 CHAOS、SABS 和 polyp 数据格式。当前二维 BMP/JPEG + LabelMe 数据需要自定义 dataset adapter。
7. 代码内存在 Linux/单 GPU 假设，包括 `.cuda()`、shell launcher 和相对 checkpoint 路径。需要通过 CLI/device wrapper 适配 Windows，而不能硬编码本机路径。

## 依赖兼容性

官方 `requirements.txt` 固定 PyTorch 2.0.1、torchvision 0.15.2，并包含 CUDA 11/Linux 专用 NCCL、triton 等包。它与本项目已验证的 Windows PyTorch 2.8.0+cu129 环境不兼容。

决策：不在主 `.venv` 整体安装官方 requirements。建立独立 `.venv-protosam` 或选择性安装最小兼容依赖，并先使用现有 torch/torchvision 进行 import 和 forward smoke test。

## Checkpoint 状态

### DINOv2 ViT-L/14

- 官方来源：Meta DINOv2。
- URL：<https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth>
- 文件大小：1,217,586,395 bytes。
- 当前状态：断点下载中；未完整前不计算 SHA-256、不加载。

### MedSAM ViT-B

- 官方记录：<https://zenodo.org/records/10689643>
- DOI：<https://doi.org/10.5281/zenodo.10689643>
- 文件名：`medsam_vit_b.pth`
- 文件大小：375,049,145 bytes。
- Zenodo MD5：`3bb6db55bd0c9ca30b61248bca72f8d6`
- License：CC BY 4.0（Zenodo record metadata）。
- 当前状态：下载多次发生 `curl (18)` 连接中断，正在从临时部分文件续传；不得视为有效 checkpoint。

## 运行结论

- 官方代码完整性：通过静态审计。
- 论文/代码核心路径一致性：通过。
- Windows/PyTorch 2.8 runtime：尚未通过。
- RTX 5060 8 GB 完整 ProtoMedSAM forward：尚未运行，显存可行性仍为 `Unknown`。
- 真实 CT ProtoMedSAM 结果：尚未产生，不得报告性能数字。
