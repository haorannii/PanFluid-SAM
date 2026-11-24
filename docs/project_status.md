# PanFluid-SAM 项目状态

更新时间：2026-11-24（Asia/Shanghai）

## 核心研究问题

How can SAM-based few-shot learning and data-efficient fine-tuning alleviate the shortage of annotated medical images for peripancreatic fluid segmentation?

项目核心是基于 SAM/MedSAM 的小样本适配、参数高效微调和真正的 support/query few-shot segmentation。U-Net 只作为低数据监督学习基线。

## 当前已验证状态

| 工作项 | 状态 | 证据边界 |
| --- | --- | --- |
| 独立私有 GitHub 仓库 | 完成 | `haorannii/PanFluid-SAM`，Private，main，非 Fork |
| Python/PyTorch/CUDA 环境 | 完成 | Python 3.10.22，PyTorch 2.8.0+cu129，RTX 5060 CUDA 可用 |
| 真实数据结构审计 | 完成 | 18 个患者目录、395 张图像、392 个 JSON、392 个完整配对 |
| LabelMe 技术转换 | 完成 | 392/392 成功，8 个原始标签独立保存，源文件零变更 |
| 最终二值目标定义 | 阻塞 | 8 个标签的医学合并/排除规则待确认 |
| 患者级划分 | 初版完成 | seed 20261124；12 train / 3 validation / 3 test；交集为 0 |
| 嵌套低数据子集 | 完成 | 1、3、5、10、全部 12 位训练患者 |
| UniverSeg 官方代码/权重 | 完成 | 固定官方 commit；预训练 GPU smoke test 成功 |
| MedSAM 官方代码 | 进行中 | 固定官方 commit；下载网络不稳定，尚未安装 |
| 医学准确率实验 | 未开始 | 最终目标 mask 尚未确认，当前不得计算 Dice/IoU |

## 数据审计摘要

- 图像：311 BMP、84 JPEG，均为 512 × 512 RGB，全部可读取。
- 标注：1,237 个 polygon，无坏 JSON、空标注、尺寸不一致或重复图像哈希。
- 三张图像没有 JSON；没有 JSON 缺失对应图像。
- 原始标签：气泡、渗出、渗出液、胰、胰腺、胰腺渗出、胰腺渗出液、胰腺渗出物。
- 患者姓名、标注者、目录名和私有 split manifest 不进入 Git。

## 小样本研究进度

- 已建立固定验证/测试患者和嵌套训练患者规模，为 annotation-efficiency curve 提供同一评价基础。
- UniverSeg 已完成官方预训练模型软件验证，可进入真实 support/query 实验。
- Shot 必须分别报告为 support image 数和 support patient 数。
- MedSAM 必须分别报告 pretrained、limited-data fine-tuning 和 PEFT 条件；提示框来源必须明确。
- Ground-truth mask 生成的测试框只能标记为 Oracle Prompt。

## 当前阻塞与下一步

1. 确认 8 个 LabelMe 标签的最终医学目标定义。
2. 按确认规则生成二值 mask 和抽样 overlay，完成视觉质控。
3. 建立统一 dataset/metric pipeline。
4. 用 1/3/5/10/12 位训练患者运行 U-Net baseline。
5. 用训练患者构造 UniverSeg support set，并在固定测试患者上评价。
6. 在稳定网络下恢复 MedSAM 源码及 ViT-B checkpoint，完成 prompt-matched inference。
7. 完成至少一次真实 MedSAM/SAM 参数更新和一种 PEFT 对照。
