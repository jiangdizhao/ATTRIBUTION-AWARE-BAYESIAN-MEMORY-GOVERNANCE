# ABMG M1-W4 归档索引

## 结论

本轮独立五视角对象级校准为 `NOT_EVALUABLE`。当前明确获准的正常记录仅含 Support 和旧 C64 校准角色，两个产品均没有完整 C1–C5 且与既有角色隔离的正常对象组。没有执行阈值计算、性能评价或状态重放。

## 研究范围

M1-W4 检查 M1-W3 的 B-cap 与 B-mask-fixed 是否能在独立正常工件确定阈值后保持漏检差异。输出校准不得改变 C0 normal memory、C1 signed correction bank、评分器、写入规则或历史反馈日历。

本轮只核查了既有授权记录、R2/M1-W3 元数据、封存状态和状态摘要。没有读取新的正常图像或标签，没有重编码特征，没有读取测试真值，没有查询 Mask 或 Type，也没有修改历史实验产物。

## 阅读顺序

1. [CALIBRATION_INPUT_INVENTORY.md](CALIBRATION_INPUT_INVENTORY.md) 记录逐产品授权资产和五视角资格。
2. [CALIBRATION_STATE_COVERAGE.md](CALIBRATION_STATE_COVERAGE.md) 记录必要评分状态的直接覆盖和恢复缺口。
3. [M1W4_FINAL_REPORT.md](M1W4_FINAL_REPORT.md) 汇总停止判定与本轮边界。
4. [MINIMUM_CALIBRATION_RECOVERY_REQUIREMENTS.md](MINIMUM_CALIBRATION_RECOVERY_REQUIREMENTS.md) 列出继续校准所需的最小资产、权限和资源假设。
5. [SAFE_AGGREGATE_STATUS.json](SAFE_AGGREGATE_STATUS.json) 提供不含身份信息的机器可读状态。

## 结果文件边界

没有创建校准锁、阈值轨迹或性能结果文件，因为资格条件在性能评价之前已经失败。M1-W3 的历史离线结果及其 `INSUFFICIENT EVIDENCE` 判定保持不变。

本归档不含工件身份、逐样本标签、图像、特征、Mask、Type、状态快照或私有路径。本轮没有产生新的私有逐项评分结果。