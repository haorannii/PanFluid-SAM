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
| 6 | 11-29 | 原始 ProtoSAM（SAM）对照；SAM vs MedSAM | 待开始 |
| 7 | 11-30 | 视官方 one-shot 稳定性决定是否做 3/5-shot 自定义扩展 | 待开始 |
| 8 | 12-01 | 多随机种子/失败案例/患者级分布，优先补核心缺口 | 待开始 |
| 9 | 12-02 | 锁定协议后运行一次独立 Test Query 评价 | 待开始 |
| 10 | 12-03 | 全流程复现、论文图表、文档和交付检查 | 待开始 |

## 固定实验协议

- Split seed：`20261124`，12 Support Pool / 3 Validation Query / 3 Test Query。
- UniverSeg shot：一个 support image-mask pair，同时报告独立 support patient 数。
- ProtoSAM 官方实验：1-way 1-shot；support 与 query 来自不同患者。
- Multi-shot ProtoSAM 如开展，必须标为项目适配，不得写成官方论文已验证能力。
- Support 仅来自 Support Pool。Query mask 仅用于独立评价。
- 验证阶段不触碰 Test Query；测试协议锁定后只运行一次正式测试。
- 非目标切片在医生确认完整标注协议前为 `Unknown`，不纳入阴性评价。

## 不可妥协的门槛

- 患者级隔离与零泄漏。
- 不使用 query/test ground truth 生成 SAM prompt 或选择最佳 mask。
- 先 smoke test，再运行完整验证。
- 所有结果来自真实运行；原始标注不修改。
- 医学数据、患者映射、权重和私有输出不进入 Git。
- ProtoSAM 默认 CCA 会只保留一个连通域；渗出任务必须报告是否关闭 CCA 以及对多灶区域的影响。

## 时间不足时的裁剪顺序

先减少 ProtoSAM multi-shot、自定义候选模型、重复随机种子和非核心可视化。不得牺牲 ProtoMedSAM one-shot、UniverSeg 真实对照、coarse/refined ablation 和患者级评价。
