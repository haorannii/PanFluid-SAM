# UniverSeg 真实 Few-shot 验证实验报告

日期：2026-11-25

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
