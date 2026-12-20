# ABMG M1-W4-R2 归档索引

**状态：** 资格修订、白名单特征准备、历史状态恢复、独立五视角正常对象校准及封存后评价均已完成。唯一科学判定为 **`FPR_CONSTRAINT_NOT_MET`**。

本轮仅修订 M1-W4-R1 的 Real-IAD 多视角身份准入规则，并完成原计划的独立正常对象校准。R1 的 `NOT_EVALUABLE` 结果、报告、脚本和收据保持原样。

## 阅读顺序

1. [M1-W4-R2 最终报告](M1W4_R2_FINAL_REPORT.md)：方法、状态覆盖、阈值、结果、判定和限制。
2. [资格修订报告](M1W4_R2_QUALIFICATION_REPORT.md)：官方 sample key 规则、与旧路径分组的逐成员对应、角色隔离和资格数量。
3. [分析锁](ANALYSIS_LOCK.md)：性能计算前冻结的身份、校准、评价及判定规则；附有最终执行脚本哈希。结果后文字勘误单列于[勘误记录](ANALYSIS_LOCK_POSTSCORE_ERRATA.md)，锁文件本身未改写。
4. [重放与复核要求](REPLAY_REQUIREMENTS.md)：实际使用的授权输入类别、可复核资产边界和仍未验证的身份风险。
5. 安全聚合文件：资格、状态覆盖、阈值轨迹、评价结果、资源摘要及总状态。它们不含工件键、图像路径、逐对象标签或分数。

## 主要结论

两产品的 B-cap 与 B-mask-fixed 均完成独立正常对象校准。宏平均 `FNR(B-cap) − FNR(B-mask-fixed)` 为 **+6.69 个百分点**，配对区块 95% 区间为 **[+4.81, +8.68] 个百分点**。但三个产品/分支操作点的实际 FPR 超过 10% 上限，因此不能声称在预定 FPR 约束下取得可部署的漏检优势。

| 文件 | 用途 |
| --- | --- |
| [M1W4_R2_QUALIFICATION_REPORT.md](M1W4_R2_QUALIFICATION_REPORT.md) | 官方身份规则及数据驱动资格证据 |
| [SAFE_QUALIFICATION_SUMMARY.json](SAFE_QUALIFICATION_SUMMARY.json) | 资格数量、角色排除与安全重复统计 |
| [SAFE_STATE_COVERAGE.json](SAFE_STATE_COVERAGE.json) | 反馈事件、历史状态和直接检查点覆盖 |
| [SAFE_THRESHOLD_TRAJECTORY.json](SAFE_THRESHOLD_TRAJECTORY.json) | 校准对象数、秩、刷新和阈值聚合 |
| [SAFE_EVALUATION_RESULTS.json](SAFE_EVALUATION_RESULTS.json) | 对象级聚合性能、配对修复/伤害及 bootstrap |
| [SAFE_RESOURCE_SUMMARY.json](SAFE_RESOURCE_SUMMARY.json) | 实际计算、显存、内存及本地缓存总量 |
| [SAFE_AGGREGATE_STATUS.json](SAFE_AGGREGATE_STATUS.json) | 本轮安全机器可读摘要 |

## 隐私与复现边界

真实身份键、白名单、图像路径、图像、特征、缓存、逐对象阈值/分数/预测、测试真值及私有收据只保存在本地忽略目录；本归档仅含代码、冻结规则及安全聚合。没有提交 `outputs/` 内容。

资格测试脚本以最小合成元数据覆盖通过、缺视角、重复相机、混合 sample key、角色重叠、别名/重复、未知必要角色和 n=9 支持，共 10 项通过。新增的五个实际执行脚本位于 `scripts/research_abmg/m1w4_r2/`。

## 官方身份依据

- [Real-IAD CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_CVPR_2024_paper.pdf)
- [Tencent 官方 Real-IAD 仓库](https://github.com/Tencent/AnomalyDetection_Real-IAD)
- [Real-IAD 官方数据集说明](https://huggingface.co/datasets/Real-IAD/Real-IAD)
