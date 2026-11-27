# Training-free Few-shot 真实验证实验报告

日期：2026-11-28

## 实验身份

- Model：UniverSeg v1
- Official source commit：`833a0c34c65e38d675e21bd48ddec6797cc03259`
- Inference：training-free support/query few-shot segmentation
- Target：Exudate（`ProvisionalAliasMapping`）
- Seed：`20261125`
- Device：RTX 5060 Laptop GPU，`cuda:0`
- Input：单通道 128 × 128，逐图 min-max 归一化
- Support mask resize：nearest
- Query probability restore：bilinear 回原始 512 × 512 后以 0.5 threshold 二值化
- Query population：3 位 validation patients 的 50 张 Exudate 阳性切片
- Test Query：未访问、未推理

## 实际标签与正式 Mask

| 原始标签 | Polygons | 阳性图像 | 患者数 | 当前处理 |
| --- | ---: | ---: | ---: | --- |
| `气泡` | 22 | 13 | 2 | 未映射，待医学确认 |
| `渗出` | 66 | 33 | 2 | Exudate 暂定别名 |
| `渗出液` | 484 | 181 | 8 | Exudate 暂定别名 |
| `胰` | 47 | 47 | 2 | pancreas 暂定别名 |
| `胰腺` | 258 | 236 | 16 | pancreas 暂定别名 |
| `胰腺渗出` | 188 | 92 | 4 | Exudate 暂定别名 |
| `胰腺渗出液` | 123 | 46 | 2 | Exudate 暂定别名 |
| `胰腺渗出物` | 49 | 35 | 2 | Exudate 暂定别名 |

合计 1,237 polygons。392 个配对均已生成独立 lossless pancreas/Exudate binary masks：pancreas 283 张阳性切片，Exudate 387 张阳性切片，均覆盖 18 位患者。三个无 JSON 图像不作为阴性；负样本语义仍为 `Unknown`。

## Support 采样

Shot 定义为一个 support image-mask pair。采样只使用 Support Pool 中含 Exudate 的切片，并使用固定 seed 的患者多样性 round-robin；同时记录独立 support patient 数。

| Shot | Support patient count |
| ---: | ---: |
| 1 | 1 |
| 3 | 3 |
| 5 | 5 |
| 10 | 10 |

未通过 validation/test mask 搜索最佳 support。所有 shot 共用同一固定 support 顺序，K-shot 是更大 support set 的严格前缀。

## 真实结果

| Shot | Slice Dice | Patient Dice | IoU | Precision | Recall | Mean runtime/slice (s) | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 | 0.0069 | 70.4 |
| 3 | 0.4025 | 0.3563 | 0.2858 | 0.5169 | 0.3921 | 0.0058 | 174.6 |
| 5 | 0.4497 | 0.4055 | 0.3185 | 0.5535 | 0.4893 | 0.0079 | 278.9 |
| 10 | 0.5329 | 0.4832 | 0.3978 | 0.5796 | 0.6047 | 0.0188 | 1061.2 |

首个 shot 的运行时间包含 CUDA warm-up 影响，不能据此得出低 shot 一定更慢。总计真实执行 200 次 query forward。

## 10-shot 患者级分布

三位验证患者的 patient Dice 最小值为 0.1844，平均值为 0.4832，最大值为 0.6408。患者间差异明显，说明总体 slice mean 会掩盖失败患者。已在私有目录生成每位验证患者最差阳性切片的 CT、ground truth、prediction、overlay 和 error map；该目录不进入 Git。

## Empty-mask 规则

- prediction 与 target 都为空：Dice/IoU/precision/recall = 1。
- target 为空但 prediction 非空：Dice/IoU/precision = 0，recall = 1。
- target 非空但 prediction 为空：Dice/IoU/recall = 0，precision = 1。

当前报告只含 target-positive slices，因此没有触发 empty-target 分支。

## 限制

1. 标签别名仍需医学确认，结果必须称为 provisional Exudate experiment。
2. 只运行一个随机种子，不能估计 support sampling variance。
3. 只评价阳性切片，不能描述 specificity 或完整阴性性能。
4. UniverSeg 将 512 × 512 缩小到 128 × 128，可能丢失小或细长病灶。
5. 三位 validation patients 数量很小；本结果不是临床验证。
6. 10-shot 不等于 10 位患者的训练；模型没有任务参数更新。

## 结论

在该固定且嵌套的 support 顺序下，更多且来自更多患者的 support image-mask pairs 与更高的 Dice 同时出现；10-shot 的 slice mean Dice 比 1-shot 高 0.3549。但单 seed 不能证明普遍的单调因果关系，后续应在验证集上运行多个预先固定 seed，且不得用测试结果选择 seed。

## ProtoMedSAM 公平 one-shot 对照

ProtoMedSAM 与 UniverSeg 1-shot 使用相同的患者级 split、相同目标类别、同一个 seed、同一固定 support 顺序的首个 image-mask pair，以及相同的 50 张 target-positive validation query。query ground truth 只在预测完成后计算指标。

| 方法 | Slice Dice | Patient Dice | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| UniverSeg 1-shot | 0.1780 | 0.1634 | 0.1025 | 0.2754 | 0.1857 |
| Prototype coarse，全部连通域 | 0.3477 | 0.3199 | 0.2309 | 0.3415 | 0.4245 |
| ProtoMedSAM，全部连通域 | 0.3852 | 0.3531 | 0.2640 | 0.3842 | 0.4658 |
| Prototype coarse，官方 confidence CCA | 0.3680 | 0.3429 | 0.2495 | 0.3925 | 0.4027 |
| ProtoMedSAM，官方 confidence CCA | 0.4087 | 0.3773 | 0.2881 | 0.4352 | 0.4511 |

### 患者级稳定性

为避免在版本库文档中写入私有 split 成员，以下只报告三位匿名验证患者的顺序无关分布：

| 方法 | 最低 patient Dice | 中位 patient Dice | 最高 patient Dice |
| --- | ---: | ---: | ---: |
| UniverSeg 1-shot | 0.0751 | 0.2042 | 0.2111 |
| ProtoMedSAM，全部连通域 | 0.0613 | 0.3742 | 0.6237 |
| ProtoMedSAM，官方 confidence CCA | 0.0833 | 0.3914 | 0.6573 |

患者间差异远大于总体均值所表现的稳定性。官方 CCA refined 对三位患者的 Dice 分别形成一个低值、一个中等值和一个较高值，不能据此声称已获得稳健临床泛化。

### Coarse 与 MedSAM refinement

- 全部连通域：平均每张 16.44 个 boxes，最多 28 个；refined Dice 比 coarse 高 0.0375。
- 官方 CCA：每张严格保留 1 个 box；refined Dice 比 coarse 高 0.0407。
- 官方 CCA 的 50 张切片中，26 张改善、21 张变差、3 张持平。
- 两个策略均没有 coarse empty prediction，但“非空”不代表定位正确。

### 私有输出与失败案例

每次运行均生成 50 个 coarse masks、50 个 refined masks、逐切片指标 CSV、summary JSON 和失败案例图。输出保存在 Git 忽略目录，原图含可能的烧录信息，因此不上传、不嵌入公开文档。

失败图显示 coarse matching 会响应肝、脾或其他软组织，并可能遗漏小目标；MedSAM 可以收紧正确 box 内的边界，但无法修复一个完全错误的上游 box。可能因素包括 one-shot 外观不匹配、DINOv2 自然图像域偏移、多灶/小病变、672 插值和未验证 HU 的 BMP 强度；这些仍是待验证解释。

### 实验边界

- 软件 smoke test：只证明模型能加载、输出有限值和适配本机 GPU，不提供医学性能结论。
- 真实验证集实验：本报告的数值，3 位 validation patients、50 张阳性切片、单 seed。
- 最终测试集实验：尚未运行，不能列为已完成。
