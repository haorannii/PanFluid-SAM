# Few-shot 方法选择决策

日期：2026-11-25

## 决策

本阶段优先采用 **ProtoMedSAM** 作为 SAM-based few-shot 主模型。它是 ProtoSAM 官方论文和仓库已提供的组合：DINOv2 + Adaptive Local Prototype Pooling 产生 coarse mask 和自动 bounding boxes，MedSAM ViT-B 根据这些合法自动 prompt 产生 refined mask。

**UniverSeg** 保留为无需任务参数更新的非 SAM support/query 对照。**ProtoSAM with original SAM** 用于比较相同 prototype prompting 下 SAM 与 MedSAM 的差异。

## 依据

- ProtoSAM 论文明确研究 1-way 1-shot，`k=1` 指一个 support image-mask pair。
- 官方论文声明默认不 fine-tune DINOv2/SAM；encoder fine-tuning 是可选扩展。
- 官方仓库包含真实 `models/ProtoMedSAM.py`，并提供 `protosam_sam_ver=medsam` 路径。
- ProtoMedSAM 直接回答“自动 prototype prompt + 医学预训练 SAM refinement 是否有效”的研究问题。
- UniverSeg 已在本机完成官方权重 smoke test，并已获得真实验证结果。

主要证据：[ProtoSAM paper](https://arxiv.org/abs/2407.07042)、[official ProtoSAM repository](https://github.com/levayz/ProtoSAM)、[official UniverSeg repository](https://github.com/JJGO/UniverSeg)。

## 不选为当前工作

- 常规 MedSAM fine-tuning、LoRA、PEFT 和全参数微调：不是当前 training-free few-shot 核心。
- U-Net/nnU-Net：属于常规监督学习，退出本阶段训练计划。
- 同时部署多个新候选：会分散十天周期内的权重、兼容性和真实实验验证。

## 官方方法与项目适配的边界

- 官方主方法：1-way 1-shot。
- 3-shot/5-shot ProtoSAM：只有在官方 one-shot 稳定后才考虑，且明确标为本项目自定义扩展。
- 官方 CCA 只保留最可信单连通域；多处不连续 Exudate 可能因此丢失。本项目首个真实适配将关闭 CCA 并为每个 coarse connected component 生成 box，同时把官方单域 CCA 作为消融。
- 任何使用 query ground truth 选择 SAM 多 mask 的代码路径均禁止用于正式推理。
