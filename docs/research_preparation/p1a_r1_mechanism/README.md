# LP-A-I-R1：属性关系机制筛查

本归档记录 2026-12-16 完成的开发性机制比较。它复用已曝光的 A-I X 反馈轨迹、冻结 DINOv2/RC-Diff 特征、D-fit 初态和固定未来探针；不是独立确认实验。

## 阅读顺序

1. [机制结果报告](A_I_R1_MECHANISM_REPORT.md)
2. [Point 定位与区域响应诊断](POINT_LOCALIZATION_DIAGNOSTIC.md)
3. [后续人工标注清单方案](NEXT_ANNOTATION_MANIFEST_PLAN.md)
4. [分析锁与来源指纹](ANALYSIS_LOCK.md)
5. [机器可读聚合结果](AGGREGATE_RESULTS.json)及同目录聚合 CSV

## 状态

**开发性结果已完成；科学结论为 INSUFFICIENT EVIDENCE FOR AN INDEPENDENT GENERALIZATION CLAIM。** 在本轮固定切片中，X/cp12 的完整 RC-Diff Recursive Ridge 比硬标签 1-NN 的组加权产品宏 BER 低 0.2083；截距单独更新没有改变预测。1-NN 覆盖了全部未来视角，但有 5 次伤害。A3 的排序变化只产生一项新的正负视角配对翻转，未来集仅有 3 个已曝光产品、12 个登记组和 21 个二元视角。

Point 诊断使用另一批已曝光 P3/G1C 视角。它们不能转移到 A-I 图像，也不能作为负区域或独立确认数据。

## 本地复现边界

公开仓库不含私有输出、图像、逐样本标签、身份映射、Point 坐标、特征张量或模型状态。复现需在本地已有的授权缓存和原始评估记录上运行。见主报告中的命令与输入 SHA。
