# 患者级数据划分报告

日期：2026-11-25

## 划分协议

- Seed：`20261124`
- Support Pool：12 位患者
- Validation Query：3 位患者
- Test Query：3 位患者
- 划分单位：患者目录，不是切片
- 三组患者交集：0
- 测试集在验证协议锁定前不运行

## 匿名患者归属

具体 Anonymous Patient ID、Original Directory 和 Dataset Split 的逐患者对应关系只保存在 Git 忽略的本地患者分类表。本报告只提交 12/3/3 的聚合数量，避免将 patient-level split manifest 放入仓库。

## 图像与标注分布

| Split | Patients | CT images | Annotated images | Pancreas-positive slices | Exudate-positive slices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Support Pool | 12 | 278 | 278 | 192 | 278 |
| Validation Query | 3 | 58 | 55 | 44 | 50 |
| Test Query | 3 | 59 | 59 | 47 | 59 |
| Total | 18 | 395 | 392 | 283 | 387 |

三张没有 JSON 的图像来自同一位验证患者；这些图像保持 `Unknown`，不进入阴性评价。

## 患者身份映射状态

- 11 个患者目录与审核表可唯一规范化精确匹配：`VerifiedExactNormalized`。
- 7 个患者目录没有唯一规范化精确匹配：`Pending`。
- 程序没有使用模糊匹配自动猜测身份。

目录本身仍是唯一 split key，因此当前切片不会跨目录泄漏；但在 7 个 Pending 对应关系由人工核实前，不能声称审核表身份核验全部完成。

## 锁定规则

1. 不根据验证或测试结果重新选择患者。
2. Support 只能来自 Support Pool。
3. Test Query 不参与 support 选择、阈值设置、prompt 设计或失败案例筛选。
4. 如人工核实发现两个目录属于同一患者，必须在任何正式测试前重新建立一次患者级 split 并记录新版本；不得静默修改。
