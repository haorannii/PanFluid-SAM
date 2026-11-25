# PanFluid-SAM 项目状态

更新时间：2026-11-25（Asia/Shanghai）

## 核心研究问题

How can training-free SAM-based few-shot segmentation alleviate the shortage of annotated medical images for peripancreatic exudate segmentation?

当前只开展真正具有 support/query 或 prototype matching 机制的 few-shot segmentation。P0 主模型为官方 ProtoMedSAM，UniverSeg 为非 SAM 对照；原始 ProtoSAM 和 coarse-mask ablation 为 P1 对照。

## 已验证状态

| 工作项 | 状态 | 证据边界 |
| --- | --- | --- |
| 独立私有 GitHub 仓库 | 完成并同步 | `haorannii/PanFluid-SAM`，Private，main，非 Fork；远端已接收 `a2050f2` |
| Python/PyTorch/CUDA | 完成 | Python 3.10.22，PyTorch 2.8.0+cu129，RTX 5060 CUDA 可用 |
| 正式数据集处理 | 完成（语义暂定） | 392 配对；独立 pancreas/Exudate masks；原始文件零修改 |
| 标签统计 | 完成 | 8 个 label、1,237 polygons；患者/图像/面积/重叠均已统计 |
| 患者匿名化 | 完成 | P001–P018 稳定映射，仅私有本地文件保存 |
| 审核表身份核实 | 部分完成 | 11 个唯一规范化匹配；7 个保持 Pending |
| 患者级划分 | 完成并保持固定 | seed 20261124；12 support / 3 validation / 3 test；零交叉 |
| UniverSeg 真实验证实验 | 完成 | 1/3/5/10-shot；50 张 Exudate 阳性验证切片；未用测试集 |
| ProtoSAM 官方源码 | 完成审计 | commit `64868c9...`；GPL-3.0；官方确有 ProtoMedSAM |
| DINOv2 ViT-L/14 权重 | 部分下载 | 1,066,061,824 / 1,217,586,395 bytes（87.6%）；不是可加载 checkpoint |
| MedSAM ViT-B 权重 | 部分下载 | 56,350,988 / 375,049,145 bytes（15.0%）；不是可加载 checkpoint |
| ProtoMedSAM 真实推理 | 未完成 | 等待两个官方 checkpoint 完整下载与校验 |

## 数据集摘要

- 18 位患者，395 张图像，392 张有 JSON 的完整配对，3 张未标注图像不作为阴性。
- pancreas：283 张阳性切片，18 位患者；Exudate：387 张阳性切片，18 位患者。
- Support Pool：278 张已标注图像；Validation Query：55 张已标注图像，其中 50 张 Exudate 阳性；Test Query：59 张已标注图像。
- `气泡` 22 polygons 保持未映射。全部别名关系仍标记为 `ProvisionalAliasMapping`。
- 七组原始 label 组合存在像素重叠；独立二值 mask 采用同类 union，不覆盖或改写原始标注。

## UniverSeg 初步结果

| Shot | Support patients | Slice Dice | Patient Dice | IoU | Precision | Recall | Peak VRAM MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 | 70.4 |
| 3 | 3 | 0.4025 | 0.3563 | 0.2858 | 0.5169 | 0.3921 | 174.6 |
| 5 | 5 | 0.4497 | 0.4055 | 0.3185 | 0.5535 | 0.4893 | 278.9 |
| 10 | 10 | 0.5329 | 0.4832 | 0.3978 | 0.5796 | 0.6047 | 1061.2 |

这些结果只针对阳性验证切片，标签映射尚待医学确认，且仅使用一个随机种子。一位验证患者的 Dice 明显较低，已生成私有失败案例图。

## 下一步

1. 请医学审核者确认候选别名是否属于同一语义，并确认 `气泡` 的处理规则及无 Exudate 标注切片是否为明确阴性。
2. 人工核实 7 个 Pending 患者目录与审核表身份。
3. 完成并校验 DINOv2、MedSAM 权重；建立独立 ProtoSAM 兼容环境。
4. 先运行官方 1-way 1-shot ProtoMedSAM，禁止查询真值参与 prompt 或 mask 选择。
5. 比较 prototype coarse mask 与 MedSAM refined mask，并单独报告关闭 CCA 的多连通病灶适配。
6. 在验证协议锁定后才运行一次独立测试集评价。
