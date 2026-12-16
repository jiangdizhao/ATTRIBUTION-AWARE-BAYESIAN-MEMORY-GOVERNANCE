# ABMG M1-W2-R1 归档索引

**Run ID:** `20261216_01`  
**状态:** `SEALED_COMPLETE`  
**实验身份:** `R2 — NEW_MATCHED_DEVELOPMENT_RUN`  
**范围:** 两个已授权开发产品；一次共享特征流、四臂匹配重放。

## 研究目的

在相同 C0 normal memory 轨迹、原始 C0 Top-32 候选、反馈顺序、正候选数量及原始 `β(E)` 生成规则下，比较真实 Mask 位置选择与只按未纠正 C0 排序选择同样数量候选，对未来五视角对象组检测排序的增量价值。唯一主比较为 `B-mask-fixed` 对 `B-count-fixed`。

## 当前科学结论

本次 R2 匹配开发流支持有限的空间排序增量：等产品宏平均全流对象组 AUROC 差为 **+0.012975**，配对时间块 bootstrap 95% CI 为 **[+0.007078, +0.019306]**。两个产品点估计均为正；sim_card_set 的产品区间跨零，且硬判定的 BER/FPR 结果随阈值日历改变。因此这项结果支持该冻结双产品流中的排序增量，不足以单独确立跨产品结论或稳定部署收益。

## 阅读顺序

1. [完整研究报告](M1W2_R1_MASK_VS_COUNT_REPORT.md)：问题、数学定义、完整指标表、机制结果、限制及判定。
2. [重建验证记录](RECONSTRUCTION_VALIDATION.md)：R2 分类、历史一致性检查、封存、资源和校验收据。
3. [共阈值机器可读结果](COMMON_THRESHOLD_RESULTS.json)：四臂完整聚合指标、主端点及时间稳定性。
4. [独立校准机器可读结果](INDEPENDENT_CALIBRATION_RESULTS.json)：各臂按原 C64 日历独立校准的完整聚合指标。
5. [写入机制聚合](WRITE_MECHANISM_SUMMARY.json)：候选集差异、强度门、C1 竞争和未来分数变化。
6. [重放缓存合同](REPLAY_CACHE_CONTRACT.md)：本地私有缓存、恢复内容、校验方式和边界。
7. `ANALYSIS_LOCK.md`、`RESOURCE_AUTHORIZATION.md`、`RECONSTRUCTION_PLAN.md`、`EXECUTION_CONTRACT.md`：冻结规则、授权、运行前计划及执行合同。
8. `../../../scripts/research_abmg/m1w2_r1/`：本轮实际运行、缓存/检查点验证及安全聚合导出脚本。

## 归档安全

仓库只包含预分析锁、执行计划、脚本和聚合结果。原始图像、特征张量、Mask/Type、逐事件及逐对象组收据、私有标签、C0/C1 检查点和预测文件留在本机 `outputs/research_abmg/m1w2_r1/20261216_01/`，均为 local-only；它们没有加入 Git。
