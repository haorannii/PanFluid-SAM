# Technical notes

This document will grow alongside verified project code. Definitions will be connected to concrete PanFluid-SAM modules and experiments rather than added as an unrelated glossary.

## Current note: driver CUDA versus PyTorch CUDA

The CUDA version displayed by `nvidia-smi` is the maximum CUDA compatibility reported by the NVIDIA driver. It does not prove that a CUDA toolkit is installed and does not determine the CUDA runtime bundled with a PyTorch wheel. The project must record both the driver and `torch.version.cuda` from the working environment.

## Current note: patient-level data splitting

Nearby CT slices from one patient are strongly related. Randomly placing slices from the same patient in training and testing would leak patient-specific appearance and inflate apparent generalization. PanFluid-SAM therefore assigns every slice from one patient to exactly one of training, validation, or testing.

## Phase 2: LabelMe audit and mask conversion

The preprocessing code treats source images and LabelMe JSON files as immutable input. It pairs files by their relative path and filename stem, so nested patient/study folders are preserved in generated outputs. The audit reports unmatched pairs, invalid images or JSON, empty annotations, image-size mismatches, duplicate image hashes, observed labels, shape types, and optional patient-ID parsing results.

Conversion requires an explicit class-to-mask-value mapping. It never assumes that an observed LabelMe label means peripancreatic fluid. Polygon, rectangle, and circle regions are supported, including multiple disconnected regions with the same label. Masks are saved as lossless 8-bit PNG files and optional overlays are generated for manual quality control.

Copy `configs/preprocessing.example.yaml` to a local configuration, verify the exact annotation label names, and set local input/output paths. The source paths are not hardcoded and relative YAML paths resolve relative to the configuration file, allowing the same commands on Windows and Linux:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\audit_labelme.py --config configs\preprocessing.local.yaml --report data\processed\audit.json
.\.venv\Scripts\python.exe scripts\convert_labelme.py --config configs\preprocessing.local.yaml --report data\processed\conversion.json
```

Generated reports, masks, and overlays under `data/processed/` remain excluded from Git. A successful conversion report is not sufficient quality assurance: overlays must be sampled visually before training. BMP pixel values must not be interpreted as Hounsfield Units unless their DICOM provenance and conversion are verified.

## Real-data audit result (private dataset, 2026-11-24)

- The directory contains 18 top-level patient folders, 395 images, and 392 LabelMe JSON files.
- Image formats are 311 BMP and 84 JPEG; all 395 images open successfully as 512 × 512 RGB.
- 392 image/JSON pairs are complete. Three images have no matching JSON; no JSON lacks an image.
- All 1,237 shapes are polygons. No invalid JSON, unreadable image, empty annotation, declared-size mismatch, or duplicate image hash was detected.
- Observed labels are `气泡`, `渗出`, `渗出液`, `胰`, `胰腺`, `胰腺渗出`, `胰腺渗出液`, and `胰腺渗出物`.
- The private workbook lists 18 patient names, nine annotators, and a modification flag. Eleven folder names match workbook patient names exactly; seven require a private mapping. Folder names, names, and annotators are not committed.
- A technical eight-class conversion preserved every observed label separately and produced 392 valid 512 × 512 `L` masks with values 0–8. This does not define the final binary fluid target.
- SHA-256 comparison before and after conversion confirmed zero source-file changes and zero source file-set changes.

### Required medical-label decision

Before training, the supervisor/annotator must confirm which of the eight labels belong to the segmentation target, whether `气泡` is part of a fluid collection or an exclusion/auxiliary finding, whether `胰` and `胰腺` are anatomy labels that must be excluded, and whether the four `渗出` variants are intended synonyms or distinct categories. Until confirmed, no binary peripancreatic-fluid metric is valid.

## Patient-level low-data split

The private split uses seed `20261124`: 12 Support Pool, 3 Validation Query, and 3 Test Query patients. Historical nested 1/3/5/10/all patient subsets remain in the private manifest, but current training-free experiments sample nested image-mask pairs from the Support Pool. Validation/test patients are fixed and pairwise patient overlap is zero.

## UniverSeg compatibility note

UniverSeg conditions a query image on labeled support image/mask pairs at inference and does not update task-specific parameters. The official implementation requires single-channel 128 × 128 inputs normalized to [0, 1]. Resizing 512 × 512 images to 128 × 128 may erase small or thin fluid regions. Support ground-truth masks use nearest-neighbour resize. Query probabilities are restored with bilinear interpolation and thresholded at original resolution; an already binary mask would instead use nearest-neighbour interpolation.

## Few-shot 核心概念与本项目实现

### Few-shot Learning 与 One-shot

Few-shot Learning 用少量带标签 support examples 定义或适配新任务。One-shot 是 `K=1` 的特例。ProtoSAM 论文研究 `1-way 1-shot`：一次只分割一个前景类别，support set 只有一个 image-mask pair。UniverSeg 的 shot 也按 image-mask pair 计数，同时必须报告这些图像来自多少位独立患者。

### Support Set 与 Query Set

Support Set 是模型允许读取图像与 mask 的参考集合。Query Set 是需要预测的图像集合；query ground truth 只能在预测完成后评价。当前 Support Pool 有 12 位患者，Validation Query 和 Test Query 各 3 位患者。任何 query/test mask 都不能生成 SAM box、point 或选择最佳输出。

### Feature Extraction、Feature Map 与 Feature Vector

Feature Extraction 将原始像素映射到更有语义的表示。Feature Map 保留空间位置，通常形状为 `C × H × W`；每个位置的 `C` 维值是一个 feature vector。ProtoSAM 用预训练 DINOv2 ViT-L/14 对 support 和 query 提取 feature maps。

### Prototype Learning 与 Masked Feature Pooling

Prototype 是某个类别的代表性 feature vector。Masked Feature Pooling 只聚合 support mask 指定区域内的特征：前景 mask 产生前景 prototype，背景区域产生背景 prototype。Query 每个位置与这些 prototypes 比较，即可产生类别相似度图，而不需要在当前数据上重新训练分类头。

### Adaptive Local Prototype Pooling

单一 global prototype 会把形状复杂、纹理不均匀的目标压缩成一个平均向量。ALP 在 support feature map 的局部窗口内提取多个 local prototypes，并保留 global prototype。官方 ProtoSAM 的 `gridconv+` 前景模式同时使用 local 与 global prototypes。

### Cosine Similarity 与 Prototype Matching

Cosine similarity 比较两个向量的方向：`cos(a,b) = (a · b) / (||a|| ||b||)`。ProtoSAM 将 support prototypes 与 query feature map 的每个位置比较，并按论文设置将相似度乘以 20，再通过 prototype aggregation 和 foreground/background softmax 得到 coarse probability map。

### Automatic Prompt Generation 与 SAM Refinement

Automatic Prompt Generation 从 coarse prediction 产生 box 或 point，不读取 query truth。ProtoMedSAM 对 coarse connected components 生成 bounding boxes；这些 boxes 输入 MedSAM prompt encoder 和 mask decoder得到 refined mask。实验必须同时保存 coarse mask、prompt 和 refined mask，才能判断 refinement 是否真实改善结果。

官方 CCA 只保留一个最可信 component。该策略适合单个器官，但可能删除离散 Exudate。项目首个多灶适配将关闭 CCA、保留多个 components，并把官方单 component 策略作为消融。

### Training-free Few-shot Segmentation

Training-free 表示目标任务推理时没有参数更新。DINOv2、MedSAM 和 UniverSeg 都使用预训练参数；support examples 通过 prototype matching 或网络条件输入改变当前预测，但不执行 optimizer step。它不能被称为 fine-tuning。

### UniverSeg CrossBlock

UniverSeg 的 CrossBlock 同时处理 query feature 和 support image-mask features，让 query 与整个 support set 在网络多层交互。它不显式生成 SAM prompt，也不在目标任务上训练。当前真实实验固定 128 × 128 输入，并在原始分辨率计算指标。

### Dice 与 IoU

设 TP、FP、FN 为像素计数：

- `Dice = 2TP / (2TP + FP + FN)`
- `IoU = TP / (TP + FP + FN)`

Dice 对重叠更宽松，IoU 更严格。项目同时报告 slice mean 和先按患者平均后的 patient mean，避免切片更多的患者支配总体结果。

## GitHub HTTPS failure diagnosis

Earlier pushes reached neither an authentication rejection nor a repository permission rejection: one connection returned no data and another was reset. A later retry used the unchanged HTTPS remote and unchanged fine-grained credential and successfully pushed the same commits. A read-only `ls-remote` query then returned the exact local `HEAD`. This evidence supports a transient network-path failure rather than an invalid token, wrong owner, wrong remote, or insufficient Contents permission.

## Session 004：实际 ProtoMedSAM 数据流与代码

### 1. Support Set 如何进入模型

`sample_support_records()` 只从 Support Pool 的 Exudate-positive records 采样，并按患者轮转形成固定、可重复的顺序。one-shot 取该顺序的第一个 image-mask pair。support mask 经 nearest-neighbour resize 到 DINOv2 的 48 × 48 patch grid；query mask 完全不进入模型，只在预测结束后传给指标函数。

### 2. DINOv2 如何提取特征

`extract_dinov2_features()` 将 RGB 图像缩放到 672 × 672，使用 ImageNet mean/std 标准化，然后读取 ViT-L/14 的 `x_norm_patchtokens`。672/14=48，因此每张图得到 `1024 × 48 × 48` feature map。support 和 query 使用同一个冻结 encoder，没有反向传播。

### 3. Prototype 如何生成

`prototype_logits()` 将 support mask 对齐到 48 × 48 feature grid。当前默认保持 Original Baseline：ALP threshold 为0.95，使用 `legacy_grid` 的8×8 prototype grid，因此在48×48 DINO特征图上采用6×6 pooling窗口；覆盖率严格大于0.95的cell形成local prototype，同时增加一个mask-weighted global foreground prototype。`official_validation` 仅在显式指定时作为兼容模式使用固定2×2窗口并产生24×24局部网格，不是默认模式。每个prototype是1024维向量。

### 4. 相似度如何计算

每个 query feature vector 与全部前景/背景 prototypes 做 cosine similarity。实现将相似度乘以 20，并按 prototype-to-query 匹配强度聚合，再对前景和背景 logits 做 softmax。输出是 48 × 48 coarse foreground probability，恢复到原始 512 × 512 后以固定阈值 0.5 二值化。

### 5. 自动 Bounding Box 如何产生

`connected_components()` 在 coarse mask 上做 8-connected component analysis。`select_connected_components()` 支持两种预先声明的策略：

- `all`：保留全部非空 components，逐个生成 `[x_min, y_min, x_max, y_max]`。
- `official_confidence_cca`：按 component 内 coarse probability mass 选择一个最可信 component，复现官方单 component 假设。

两种策略都只读取 coarse prediction/probability，不读取 query ground truth。空 coarse prediction 会得到空 box 列表并返回空 refined mask。

### 6. MedSAM 如何完成最终分割

`refine_with_medsam()` 将 query RGB 缩放到 1024 × 1024，经过 MedSAM image encoder；每个自动 box 单独缩放到 1024 坐标并送入 prompt encoder 和 mask decoder。多个 box 的概率以像素最大值合并，再恢复到 512 × 512 并固定阈值化。逐 box 推理绕开了官方多 box tensor shape 的隐含限制。

### 7. 主要文件职责

| 文件 | 职责 |
| --- | --- |
| `src/panfluid_sam/fewshot/protomed_sam.py` | 权重加载、预处理、DINO 特征、ALP prototype matching、CCA/boxes、MedSAM refinement、完整验证与私有输出 |
| `src/panfluid_sam/fewshot/universeg.py` | UniverSeg support/query 采样、预处理、推理和评价 |
| `src/panfluid_sam/fewshot/metrics.py` | Dice、IoU、precision、recall 与 empty-mask 规则 |
| `scripts/run_protomed_sam_one_shot.py` | 真正 one-shot 验证的薄 CLI 入口 |
| `scripts/smoke_test_protomed_sam.py` | synthetic GPU import/load/forward 检查，不产生医学结论 |
| `scripts/create_protomed_sam_figures.py` | 读取私有预测并生成本地失败案例图，结果不进入 Git |
| `tests/test_protomed_sam.py` | components、官方 confidence CCA、prototype shape 与 finite output 的 synthetic tests |

### 8. 当前真实结论边界

在固定 one-shot 验证中，MedSAM refinement 提高了总体均值，但并非逐切片稳定：官方 CCA 有 26 张改善、21 张变差、3 张不变。推测性原因包括单个 support 与 query 外观差异、自然图像 DINO 特征的域偏移、目标小且多灶、BMP 强度不具备已验证的 HU 语义，以及 coarse localization 错误。以上是与失败图一致的工程假设，不是已证明的因果结论。

## Session 005：实现审查与 HD95

### 权重和源码加载

- DINOv2 由固定本地 revision `7764ea0` 的 `torch.hub` 入口构建，随后以 `strict=True` 加载 ViT-L/14 state dict。
- MedSAM 使用 ProtoSAM commit `64868c909668aac9ad517f7192a2712e88268e8f` 内的 Segment Anything implementation，registry 构建 ViT-B 并加载 `medsam_vit_b.pth`。
- Session 005 重新运行资产检查：DINOv2 SHA-256 和 MedSAM MD5/SHA-256 均与项目固定值一致。partial archive 不参与运行。

### Support 与 query truth 的隔离

真实 manifest 进入模型前会验证 patient/image 不能跨 `support_pool`、`validation_query`、`test_query`。Support sampler 只允许 `support_pool` 内 Exudate-positive image-mask pairs。单元测试用两个互补 support masks 证明 prototype logits 会随 support mask 改变。

ProtoMedSAM 现在先完成全部 DINO coarse prediction、自动 component/box 和 MedSAM refinement，再读取 query target 计算指标。自动路径中没有 query-GT box、point、best-mask 选择或阈值选择。独立 MedSAM control 明确读取 query GT 产生一个 tight box，并在输出中写入 `uses_query_ground_truth=true`、`automatic_segmentation=false` 和 `Ground-truth Box Prompt (Oracle Prompt)`。

### HD95 定义

HD95 使用 2D 四连通 inner surface，计算 prediction surface 到 target surface 以及反向 surface distance 的联合第 95 百分位。实现为纯 NumPy 精确平方 Euclidean distance transform，并用 brute-force 小数组测试交叉验证。

- 两者均空：HD95 = 0。
- 仅一者为空：HD95 = 图像平面对角线，作为有限最坏惩罚。
- 当前 BMP/JPEG 没有已验证 pixel spacing/DICOM provenance，因此 spacing 固定为 `(1, 1)`，单位只能是 pixel，不能写成 mm。

### Test protocol closure

独立 test 在 validation-selected official confidence CCA、seed `20261125`、threshold 0.5 下运行一次。后续不得利用 test 结果调整 support、阈值、component policy、输入大小或 prompt。新的改进必须回到 validation，未来 confirmatory evaluation 需要预注册或新数据。

### 性能解释边界

推理时间只覆盖同步后的模型 forward：UniverSeg forward、DINO feature/prototype stage、MedSAM image encoder/prompt decoder；不包含模型加载、磁盘 I/O、保存预测或 HD95 后处理。GPU memory 是 PyTorch peak allocated memory，ProtoMedSAM 分 DINO 与 MedSAM stage 报告，不是系统级总显存占用。

自动 ProtoMedSAM 在 test 上相对 coarse Dice 增加 0.0221，但 HD95 增加 5.60 px，且 24/59 切片 Dice 退化。Oracle MedSAM 显著更强，支持“自动定位仍是主要瓶颈之一”这一工程推断；它不能证明 prototype 是唯一原因，也不能与自动方法作同条件排名。

## ALP foreground coverage threshold ablation implementation

当前项目实现中的 ALP local prototype coverage 比较使用严格 `>`，不是 `>=`。原始默认值为 `0.95`。局部前景原型来自 support feature grid 的平均特征，其对应 support mask grid coverage 必须大于阈值；mask-weighted global foreground prototype 始终加入。若没有合格 local foreground prototype，则使用 global prototype 作为原有 fallback。

本次消融参数只控制 local foreground prototype coverage。Local background prototype coverage 固定为原始 `0.95`，因此 0.80/0.90/0.95 三组的唯一算法变量是前景筛选阈值。Support DINO feature 仍只提取一次并在所有 queries 中复用；当前 `prototype_logits` 会对每个 query 重新构造相同的 support prototype set，这不改变数值结果，但 local prototype count 会逐 query 明确记录。

每个阈值目录同时保存 `predictions/coarse/` 和 `predictions/refined/`，以及兼容既有工具的 legacy mask 目录。`metrics.csv` 同时记录 threshold、support、seed、query、local foreground prototype count、coarse/refined overlap metrics 和 patient Dice。报告生成器只接受固定 50-query Validation、相同 support/seed/query order、`official_confidence_cca` 且全部预测齐全的三组输出。

可视化在原始像素网格读取 CT、GT 与预测；任何 shape mismatch 都会报错，不对 mask 做缩放、平滑或形态学修改。颜色定义为 TP 绿色、FP 红色、FN 蓝色。代表病例按三组 refined Dice 的逐病例均值排序，选择最小、最接近中位数和最大值，避免偏向某一个阈值。

输出中的 `Recall` 是像素级 sensitivity，不是实例级 lesion detection recall。

完整 Validation 运行显示，0.80、0.90 和0.95的 local foreground prototype count 均为0。由于筛选条件为严格 `>`，当前 support mask 在 8 × 8 ALP grid 下没有任何 pooled cell 的前景覆盖率超过0.80；三组因此都使用相同的 global foreground prototype fallback。三组 coarse/refined mask 的 SHA-256 与逐切片指标完全一致，不能认定任一阈值分割效果更好。保留0.95只能作为保持原始 baseline 的保守选择，而不是性能优势结论。

### Support coverage grid audit

For the fixed support, DINOv2 receives 672 × 672 input and produces a 48 × 48 patch-token feature map because ViT-L/14 uses 14-pixel patches. The number `14` is the patch side length, not the runtime prototype-grid side length.

- Current adapter: `kernel = 48 // 8 = 6`; `avg_pool2d` therefore produces an 8 × 8 non-overlapping grid. Its maximum foreground coverage is 25/36 = 0.6944.
- Hypothetical 14 × 14 adaptive pooling after nearest-neighbour mapping to 48 × 48: maximum 15/16 = 0.9375; strict `>0.80` and `>0.90` each select one cell, while `>0.95` selects none. This is diagnostic only and is not the current or pinned official path.
- Pinned ProtoSAM validation: `validation_protosam.py` passes `isval=True, val_wsize=2`; `MultiProtoAsConv.get_prototypes` uses `F.avg_pool2d(..., val_wsize)`. At 48 × 48 this is a 24 × 24 grid with 2 × 2 windows. The support has four cells at coverage 1.0, so strict `>0.95` selects four local prototypes.

The pinned function named `sliding_window_confidence_segmentation` is a separate query-confidence post-processing helper and is disabled in the supplied configuration. The support-prototype operation is ordinary non-overlapping average pooling because PyTorch defaults stride to kernel size when stride is omitted.

### Pooling alignment completion and claim boundary

The adapter exposes two explicit paths. `legacy_grid` is the restored default and preserves the historical target-grid implementation (`prototype_grid_size=8`, hence a 6×6 window on 48×48 features). `official_validation` remains available explicitly and applies the pinned `val_wsize=2`. Both use strict `>` and the unchanged threshold 0.95. The global foreground formula and the empty-local fallback remain unchanged.

For the fixed real support, the official path produces four local foreground prototypes plus one global foreground prototype. The same 2×2 pooling and strict background threshold produce 554 local background prototypes. When local foreground prototypes are present, the implementation concatenates them with the global vector before `_prototype_score`; a unit test confirms this path changes query logits relative to a forced global-only fallback.

The full 50-query Validation comparison yielded refined Dice 0.1549 after alignment versus 0.4087 for the historical 6×6 adapter. This is an observed single-support result, not evidence that official 2×2 pooling is universally inferior. Alignment of this local pooling path must not be described as complete reproduction of every ProtoSAM implementation detail. No further ALP threshold, pooling-window, or shot exploration is planned.

### N=5 one-shot support sensitivity

Five fixed seeds each select exactly one support image-mask pair and rebuild prototypes before predicting the same 50 Validation queries. This is repeated one-shot inference, not simultaneous five-shot conditioning. With the restored historical 6×6 grid, all five supports selected zero local foreground prototypes, so differences arise from the support-dependent global foreground/background prototype representation rather than local foreground count.

The five refined mean Dice values have arithmetic mean 0.418634, sample SD 0.076266, and range 0.213241. This SD measures variation across support draws; it must not be described as slice-level uncertainty or a confidence interval. Five observations from four support patients remain too few for a population-level variance claim.
