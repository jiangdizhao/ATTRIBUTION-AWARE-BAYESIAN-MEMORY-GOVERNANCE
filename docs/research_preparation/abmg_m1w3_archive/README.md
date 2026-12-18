# ABMG M1-W3 归档索引

## 研究目的

比较完全只用 Binary 反馈、正向候选最多写入 8 个的 B-cap，与既有 B-mask-fixed 在相同 R2 C0 normal memory 轨迹、候选、查询日历、C1 容量及评分机制下的对象级 FPR 上限端点表现。B0 和 B-count-fixed 是既有参照。B-count-fixed 需要 Mask 提供每事件候选数量，只能作为诊断臂。

## 完成状态

一次 B-cap 匹配重放、全部产品预测封存、封存后四臂离线 FPR-cap 评价、输入/时序核验、配对时间块 bootstrap 及安全聚合归档均已完成。独立五视角正常对象校准为 `NOT_EVALUABLE`。科学判定为 **INSUFFICIENT EVIDENCE**：Mask 两产品点估计均降低 FNR，但宏平均 95% 区间下界未超过预锁的 1 个百分点实用门槛，也没有落入等效界。

## 阅读顺序

1. [M1W3_ANALYSIS_LOCK.md](M1W3_ANALYSIS_LOCK.md)：结果揭示前固定的实验与分析合同。
2. [CACHE_VALIDATION.md](CACHE_VALIDATION.md)：R2 缓存、身份、候选顺序及状态验收。
3. [BINARY_FEATURE_ISOLATION.md](BINARY_FEATURE_ISOLATION.md)：Binary 白名单、封存顺序和合成隔离测试。
4. [M1W3_BCAP_VS_MASK_REPORT.md](M1W3_BCAP_VS_MASK_REPORT.md)：完整研究方法、结果、限制和判定。
5. [OFFLINE_FPR_CAP_RESULTS.json](OFFLINE_FPR_CAP_RESULTS.json)：安全的组级聚合指标、阈值、配对差和 bootstrap。
6. [WRITE_MECHANISM_SUMMARY.json](WRITE_MECHANISM_SUMMARY.json)：按产品、臂和反馈方向的候选/强度/写入/C1 容量聚合。
7. [CACHE_VALIDATION_SUMMARY.json](CACHE_VALIDATION_SUMMARY.json)：无逐项身份的可机读缓存/输入/运行验收数量。
8. [OBJECT_CALIBRATION_STATUS.md](OBJECT_CALIBRATION_STATUS.md)：独立对象级校准的资格与缺口。

## 可复现代码

- `scripts/research_abmg/m1w3/bcap_engine.py`：无 Mask/Type/m 输入的 K=8 Binary 写入和整图评分。
- `scripts/research_abmg/m1w3/binary_projection.py`：单字段 Binary 白名单投影。
- `scripts/research_abmg/m1w3/replay_bcap.py`：唯一一次 R2 缓存匹配重放与逐组封存。
- `scripts/research_abmg/m1w3/preflight_r2_inputs.py`、`validate_r2_cache_safely.py`：不打开图像或标签的只读身份/缓存检查。
- `scripts/research_abmg/m1w3/evaluate_offline_fpr.py`：只在 B-cap global seal 后读取既有对象组标签投影并评价。
- `scripts/research_abmg/m1w3/archive_aggregates.py`：移除私有逐项身份/状态摘要后导出安全归档 JSON。
- `scripts/research_abmg/m1w3/test_bcap_isolation.py`、`test_fpr_endpoint.py`：7 个合成合同测试，不加载研究缓存。

完整预测、Binary 反馈收据、事件级写入、状态快照和原始 R2 缓存只保留在本地 `outputs/research_abmg/m1w3/20261218_01/` 与原 R2 目录，均不属于仓库归档。
