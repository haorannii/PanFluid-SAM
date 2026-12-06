# PanFluid-SAM 十天开发计划

项目周期：2026-11-24 至 2026-12-03。当前为 Day 5。

## 本阶段交付目标

核心交付是 training-free SAM-based few-shot segmentation 的真实证据：官方 ProtoMedSAM one-shot、UniverSeg support/query 对照、prototype coarse mask 与 SAM/MedSAM refinement 对比，以及患者级评价。

常规 MedSAM fine-tuning、LoRA、PEFT、全参数微调、U-Net 和 nnU-Net 训练不属于本阶段。已有历史内容保留。

## 双环境分工

- Environment A：本地 Windows、RTX 5060 Laptop 8 GB。负责全部数据处理、真实 few-shot inference、smoke test、调试、指标和可视化。
- Environment B：教授资源，具体 GPU、系统、调度器、存储和访问方式均为 `Unknown`。只在隐私与伦理要求确认后用于高分辨率推理、重复种子或患者级交叉验证。

## 每日计划

| Day | 日期 | 主要交付 | 当前状态 |
| ---: | --- | --- | --- |
| 1 | 11-24 | 仓库、环境、数据审计、患者级初版 split、UniverSeg 软件 smoke test | 完成 |
| 2 | 11-25 | 正式语义 mask、匿名患者表、真实 UniverSeg 验证实验、ProtoSAM/权重部署 | 完成 |
| 3 | 11-26 | ProtoSAM 兼容适配、官方 one-shot smoke test | 完成；未改动主 PyTorch/CUDA |
| 4 | 11-27 | ProtoMedSAM 真实 CT one-shot 适配；合法自动 prompt | 完成；50 张验证切片 |
| 5 | 11-28 | Coarse mask vs MedSAM refined mask；多连通病灶检查 | 完成；全部连通域与官方 CCA 均已运行 |
| 6 | 11-29 | Session 005 实现审查、HD95、真实 smoke、锁定协议后独立 Test Query | 完成；59 张阳性 test slices |
| 7 | 11-30 | 回到 validation 分析小目标/定位失败；不得基于 test 调参 | 待开始 |
| 8 | 12-01 | 如资源许可，在 validation 做预先声明的重复 seed；优先补核心缺口 | 待开始 |
| 9 | 12-02 | 整理 test 结果与 patient-level 分布；不再重复 test 推理 | 待开始 |
| 10 | 12-03 | 全流程复现、论文图表、文档和交付检查 | 待开始 |

## 2026-12-06 后续维护任务

- ALP foreground coverage threshold 0.80/0.90/0.95 的代码、测试、固定50张 Validation 运行和报告生成均已完成。
- 三组均未产生 local foreground prototype，预测与指标完全一致；当前消融不能支持更换原始0.95 baseline。
- 已将 Support Prototype Pooling 对齐 pinned ProtoSAM validation：`val_wsize=2`，48×48 feature map 输出24×24网格；固定Support产生4个local foreground prototypes。
- 对齐实现只完成一组 threshold 0.95 的固定50张Validation。Refined Dice由历史6×6的0.4087降至0.1549，结果如实保留。
- ALP方向到此停止：不再搜索阈值、pooling窗口、shot数，不引入新模型或训练；Test继续锁定且不重跑。
- 已完成Original ProtoMedSAM N=5 Support Validation：五个预设seed各自独立进行一次1-shot推理，50张Validation Query顺序固定；五轮Dice均值0.418634、样本标准差0.076266。该结果用于量化Support选择敏感性，不触发调参或Test重跑。

## 固定实验协议

- Split seed：`20261124`，12 Support Pool / 3 Validation Query / 3 Test Query。
- UniverSeg shot：一个 support image-mask pair，同时报告独立 support patient 数。
- ProtoSAM 官方实验：1-way 1-shot；support 与 query 来自不同患者。
- Multi-shot ProtoSAM 如开展，必须标为项目适配，不得写成官方论文已验证能力。
- Support 仅来自 Support Pool。Query mask 仅用于独立评价。
- 验证阶段不触碰 Test Query；Session 005 已在协议锁定后完成一次正式 test，后续保持关闭。
- 非目标切片在医生确认完整标注协议前为 `Unknown`，不纳入阴性评价。

## 不可妥协的门槛

- 患者级隔离与零泄漏。
- 不使用 query/test ground truth 生成 SAM prompt 或选择最佳 mask。
- 先 smoke test，再运行完整验证。
- 所有结果来自真实运行；原始标注不修改。
- 医学数据、患者映射、权重和私有输出不进入 Git。
- ProtoSAM 默认 CCA 会只保留一个连通域；渗出任务必须报告是否关闭 CCA 以及对多灶区域的影响。

## 时间不足时的裁剪顺序

先减少 ProtoSAM multi-shot、自定义候选模型、重复随机种子和非核心可视化。不得牺牲已完成的 ProtoMedSAM one-shot、UniverSeg 真实对照、coarse/refined ablation、独立 test 和患者级评价。原始 ProtoSAM/SAM control 只有在 exact checkpoint 与许可验证后才恢复。
