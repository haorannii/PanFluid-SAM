# PanFluid-SAM 项目状态

更新时间：2026-12-06（Asia/Shanghai）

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
| ProtoMedSAM 真实验证 | Validation pooling 已对齐 | pinned validation 的2×2窗口已实现；固定1-shot、50张Validation完成。既有独立Test仍是历史6×6适配器结果，未重跑 |
| 独立测试集 | 已执行一次 | 协议先在验证集锁定；3 位固定 test 患者、59 张 Exudate 阳性切片 |
| HD95 | 已实现并测试 | 单位为 pixel；四连通内边界；单侧空 mask 使用图像对角线惩罚 |
| MedSAM control | 已完成 | 明确标记 `Ground-truth Box Prompt (Oracle Prompt)`，不作为自动分割 |
| ALP 前景阈值消融 | 完成 | 0.80/0.90/0.95 各完成固定50张 Validation；三组 local foreground prototypes 均为0，预测与指标完全相同；Test 未访问 |
| ALP Pooling 对齐 | 完成并停止继续探索 | 2×2→24×24、threshold 0.95；固定Support产生4个local FG；50张Validation Refined Dice 0.1549；Test未运行 |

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

全部验证结果只来自一个 seed、3 位验证患者和 target-positive slices。官方 CCA 的 refined Dice 比 coarse 高 0.0407，但 21/50 切片变差、3/50 持平，因此 MedSAM refinement 并非逐切片稳定增益。

### ALP Support Pooling 对齐（Validation-only）

| 实现 | Pooling | Local FG | Coarse Dice | Refined Dice | Patient Dice | IoU | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史适配器 | 6×6→8×8 | 0 | 0.3680 | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 |
| pinned validation 对齐 | 2×2→24×24 | 4 | 0.1312 | 0.1549 | 0.1435 | 0.0941 | 0.3294 | 0.1233 |

修正后 3/50 张 refined Dice 提高、44/50 下降、3/50 不变。该结果用于实现一致性检查，不触发继续调参，也不代表完整 ProtoSAM 已完全复现。

## Session 005 独立测试结果

测试协议在查看 test 指标前已锁定：固定 patient split、support seed `20261125`、ProtoMedSAM official confidence CCA、阈值 0.5、仅阳性切片。59 张 query 来自 3 位固定 test 患者。HD95 因无可信空间间距而使用 pixel，不是 mm。

| 方法 | 条件 | Slice Dice | Patient Dice | IoU | HD95 px | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UniverSeg | 1-shot / 1 support patient | 0.2038 | 0.2072 | 0.1190 | 64.56 | 0.2710 | 0.1931 |
| UniverSeg | 10-shot / 10 support patients | 0.4932 | 0.5070 | 0.3441 | 50.56 | 0.4944 | 0.5526 |
| Prototype coarse | 1-shot official CCA | 0.3728 | 0.3815 | 0.2423 | 73.45 | 0.3868 | 0.3946 |
| ProtoMedSAM | 1-shot official CCA | 0.3949 | 0.4060 | 0.2666 | 79.05 | 0.4302 | 0.4020 |
| MedSAM ViT-B | **Ground-truth Box Prompt / Oracle** | 0.6561 | 0.6634 | 0.5066 | 35.44 | 0.5561 | 0.8472 |

Oracle MedSAM 读取 query GT 生成单一紧致 box，不能称为自动分割或 few-shot。ProtoMedSAM 在相同 1-shot support 预算下明显优于 UniverSeg 1-shot，但弱于使用 10 个 support image-mask pairs 的 UniverSeg 10-shot。ProtoMedSAM refinement 相对 coarse 的平均 Dice 为 +0.0221，而 HD95 变差 5.60 px；34/59 切片 Dice 改善、24/59 退化、1/59 持平。

## 当前限制与下一步

1. 医学审核者仍需确认 Exudate 别名、`气泡` 和阴性切片定义。
2. 独立 test 已完成，不再基于 test 指标修改阈值、support、CCA 或 prompt 策略；后续方法开发回到 validation。
3. 原始 ProtoSAM/SAM 对照仍缺 verified SAM checkpoint；在资源和许可证确认前不填充结果。
4. 可在 validation 上研究小目标、多灶保留和 support 选择，但必须预注册后续任何 confirmatory protocol。
5. 教授 GPU 环境规格和合规条件仍为 `Unknown`，不能假定配置或上传医学数据。
6. ALP validation pooling 已按 `val_wsize=2` 修正并完成一次固定50张Validation；该方向停止继续搜索阈值、窗口或shot数。
7. 历史 independent Test 使用6×6适配器，不得因本次Validation结果重跑或替换；所有ALP结果必须明确区分历史适配器与局部pooling对齐实现。

## Original ProtoMedSAM N=5 Support Validation

固定原始6×6/8×8、threshold 0.95、1-shot和official confidence CCA，在完全相同的50张Validation Query上完成五个预设Support seed。五轮全部成功，使用5张不同Support CT、覆盖4位Support患者；Refined Mean Dice为0.408702、0.529959、0.432812、0.316717、0.404979。

跨Support结果为 `0.418634 ± 0.076266`（样本标准差，ddof=1），极差0.213241。该结果说明单Support选择会显著影响当前ProtoMedSAM one-shot Validation表现。Test继续锁定，本结果不是独立Test结论。
