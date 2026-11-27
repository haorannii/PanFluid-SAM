# PanFluid-SAM 项目状态

更新时间：2026-11-28（Asia/Shanghai）

## 核心研究问题

How can training-free SAM-based few-shot segmentation alleviate the shortage of annotated medical images for peripancreatic exudate segmentation?

当前 P0 主模型为官方 ProtoMedSAM one-shot，UniverSeg 为非 SAM training-free 对照；prototype coarse mask 是 MedSAM 实际增益的必要消融。普通 MedSAM 微调、LoRA、PEFT、U-Net 和 nnU-Net 不在当前十天范围内。

## 已验证状态

| 工作项 | 状态 | 真实证据 |
| --- | --- | --- |
| 私有 GitHub 仓库 | 完成 | `haorannii/PanFluid-SAM`，Private，`main`，独立个人仓库 |
| 本地计算环境 | 完成 | Python 3.10.22、PyTorch 2.8.0+cu129、RTX 5060 CUDA 可用 |
| 正式语义 mask | 完成（语义暂定） | 392 个配对；pancreas 与 Exudate 独立 mask；源数据零修改 |
| 患者级划分 | 完成并冻结 | seed `20261124`；12 support / 3 validation / 3 test；零交叉 |
| UniverSeg 真实验证 | 完成 | 1/3/5/10-shot；50 张 Exudate 阳性验证切片；未用测试集 |
| ProtoSAM 官方源码 | 完成 | commit `64868c909668aac9ad517f7192a2712e88268e8f`，GPL-3.0 |
| DINOv2 源码与权重 | 完成 | revision `7764ea0`；ViT-L/14 权重完整且 SHA-256 已固定 |
| MedSAM 权重 | 完成 | `medsam_vit_b.pth`，375,049,145 bytes；官方 MD5 完全匹配 |
| ProtoMedSAM GPU smoke | 完成 | synthetic DINO coarse 与 MedSAM refinement 均为 finite output |
| ProtoMedSAM 真实验证 | 完成 | 同一 1-shot support 预算、50 张固定验证切片；coarse/refined 和 CCA 消融均完成 |
| 最终测试集 | 未执行 | 保持独立，尚未用于方法选择或结果报告 |

## 数据集与标签状态

- 18 位患者，395 张图像，392 张完整图像/JSON 配对；3 张缺少 JSON 的图像不作为阴性。
- pancreas 暂定别名：`胰`、`胰腺`，283 张阳性切片，覆盖 18 位患者。
- Exudate 暂定别名：`渗出`、`渗出液`、`胰腺渗出`、`胰腺渗出液`、`胰腺渗出物`，387 张阳性切片，覆盖 18 位患者。
- `气泡` 尚未映射：22 个 polygons、13 张图像、2 位患者。
- 以上仍为 `ProvisionalAliasMapping`，不能直接等同于经临床确认的胰周液体集合。

## 真实验证结果

### UniverSeg

| Shot | Slice Dice | Patient Dice | IoU | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 |
| 3 | 0.4025 | 0.3563 | 0.2858 | 0.5169 | 0.3921 |
| 5 | 0.4497 | 0.4055 | 0.3185 | 0.5535 | 0.4893 |
| 10 | 0.5329 | 0.4832 | 0.3978 | 0.5796 | 0.6047 |

### 公平 one-shot 对照

| 方法 | Slice Dice | Patient Dice | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| UniverSeg 1-shot | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 |
| Prototype coarse，全部连通域 | 0.3477 | 0.3199 | 0.2309 | 0.3415 | 0.4245 |
| ProtoMedSAM，全部连通域 | 0.3852 | 0.3531 | 0.2640 | 0.3842 | 0.4658 |
| Prototype coarse，官方 confidence CCA | 0.3680 | 0.3429 | 0.2495 | 0.3925 | 0.4027 |
| ProtoMedSAM，官方 confidence CCA | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 |

全部结果只来自一个 seed、3 位验证患者和 target-positive slices。官方 CCA 的 refined Dice 比 coarse 高 0.0407，但 21/50 切片变差、3/50 持平，因此 MedSAM refinement 并非逐切片稳定增益。

## 当前限制与下一步

1. 医学审核者仍需确认 Exudate 别名、`气泡` 和阴性切片定义。
2. 先补原始 ProtoSAM（SAM）公平对照；不触碰最终测试集。
3. 视验证协议是否稳定，再决定固定多 seed 或 multi-shot 扩展；multi-shot 必须明确标为项目适配。
4. 锁定方法、阈值、连通域策略和支持集协议后，才允许一次性运行独立测试集。
5. 教授 GPU 环境规格和合规条件仍为 `Unknown`，不能假定配置或上传医学数据。
