# LP-A-I：上下文证据与稀疏反馈学习筛查

生成时间：2026-12-02T03:52:13+00:00 UTC

## 执行边界与工程状态

- 工程状态：PASS。只使用 E2-A1 注册的 102 项 DINOv2 冻结特征和 P3 注册的 80 个 D-eval 视角特征；未读取图像、异常 mask、normal cache 或模型权重，未用 GPU，未提取新特征。
- P3 的 80 个 Novelty ROI 在读取 FIRST 标签、Point 与重复状态前已写入并封存。D-fit 用于初始化；W/X 分开从独立初态运行，逐事件执行预测封存→揭示反馈→更新；未来标签只在轨迹封存通过后进入 evaluator。
- 注册输入 SHA-256：E2 registered `820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63`；canonical `0fca669b4f69ed2071b4f4c0ce8f60728c6bd0e6efe126be580f23037b748133`；DINOv2 feature manifest `3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf`。
- Feedback tape SHA-256：`13561809074aad72e2f13289723ccba8addc4768395480c50d3173abf66e8cc1`；Stage-A seal：`4a7e309e44319a6edd989fd22ccbba1d6f0e8d164a9b1cff6d3329be2a109a1e`；trajectory receipt：`5224c2421e693a2f5baef4cd527fafa5b1b877a37b130419434f2922df6102f8`。
- 区域特征 seal：E2 ROI `1a3b2288fef92cead647652341ff05fa24f78032fc8643113129a7dda9542570`；P3 ROI `8b063bcdcb8f5bb88b0bb51bbefb2e5ea3e2e69705159333cb2fa4afecfe4d27`；P3 geometry `ffe692d1afff98f8d3f2845afe4158a05f8c085bd01e0bc7a6a4d799b7442d67`；representation manifest `d781acd1c391116e33318f42f10305f24b41a9b31681ccb57153b33bf4b9a6d4`；projection matrix `0dc020d751951d1805e0b4aeaa86c1c339059e01e9b5e7e4da39f79e58b156ff`。
- 执行实现 SHA-256：`context_core.py` `6a00cc06abf220ba32c535c623d3b0ec0d698508df99976baba93211a21a1c4c`；`command_prepare` `61459fc43ef27f5818744dceab02ad064eaaba8dff1f9443ff240373e4d298a5`；`command_run_learning` `2cd7252d19a3fd4195984c045923c8876a8d3360e38ded764fe1f51fdd163877`；`_evaluate_learning` `988d4e3a16e9a179593904865dab42cb42c38b8e0ce15df778c0fd8d274b5b6f`；`_localization_evaluation` `7dd36924d6be7c734e774c7aae8191158dbbde28dcfe51cdcfe9c2945c9269d1`；`test_context.py` `af6e770c98e650d8aab116096f5b82a078aee6b7df214b09a278af37fcd2ba3f`。这些执行函数在完整运行后未再修改；runner 的报告包装与 CLI 输出摘要随后做了工程调整。
- 汇总运行配置：`outputs/research_d6/p1a_context/run_configuration.json`，SHA-256 `5f674ff23c265868f5752666efa847066bcca34626b014ee52ab884e778ef3ee`；该文件是从固定 runner 常量与封存收据生成的事后审计快照，不冒充预运行配置封存；任务中的方法参数在看结果前已固定。文件只含汇总元数据。
- D-fit 有 54 项：27 Present、25 Absent、2 Uncertain；其中 52 个二元首标用于初始化，Unknown 未作负例。W 首次反馈为 5P/6A/1U，X 为 7P/5A。
- W 未来标签为 14P/7A/3U，X 为 12P/9A/3U；两边均有 21/24 个二元视角，N/A 为 0。每个协议有 12 个反馈事件、24 个未来视角及 12 个未来登记组。组内反馈/未来隔离通过；跨协议角色有交叉：6 个 W 反馈身份也在 X 未来，另有 6 个反向交叉，仍分别使用完全独立的模型与反馈状态。sample-key 是操作性分组，不能视为已验证独立物件。
- 合成测试 14 项通过，涵盖身份与角色隔离、valid mask、ROI/context 不重叠、Point 边界、递归 Ridge 对照直接增广解、反馈揭示顺序与未来标签置换负控；命令输出见 Git-ignored `outputs/research_d6/p1a_context/test_results.txt`。
- 执行记录：首次学习器尝试因初始化循环错误地预写 cp0–cp12 而提前停止，write-once 保护拒绝覆盖错误 cp1；未运行 evaluator、未读取未来标签。该尝试已读取授权 D-fit 标签和 W 第 1 个合法反馈（事件预测先封存后揭示）。清除不完整临时轨迹后，完整回放再次读取了同一批 D-fit 标签及这条既定 W 反馈；该次合法反馈因此被访问两次。没有使用未来标签选参，最终 receipt 只对应之后的完整轨迹。

## A-I-1：人工 Point 定位诊断

P3 D-eval FIRST 为 23 Present、55 Absent、2 Uncertain、0 N/A。Present 的有效 Point 为 23/23；无效坐标和缺失 Point 均为 0。6 组 D-eval 盲重复均一致，故敏感性集与主分析相同。

| 指标 | 主分析 | 敏感性分析 |
|---|---:|---:|
| Novelty ROI PointHit | 1/23（4.3%） | 1/23（4.3%） |
| 均匀合法随机窗口期望 PointHit | 1.0% | 1.0% |
| ROI 中心到 Point 平均距离 | 193.2872 px | 193.2872 px |
| 随机窗口期望中心距离 | 196.0347 px | 196.0347 px |

PointHit 只表示所选 3×3 窗口含 Point 映射 patch，不是区域 mask、IoU、precision 或 recall。总体仅比随机 PointHit 高 3.35 个百分点，中心距改善 2.75 px，定位证据较弱。

| 产品 | Present | 有效 Point | PointHit | 随机命中期望 | ROI 中心距 | 随机中心距 | 登记组 |
|---|---:|---:|---:|---:|---:|---:|---:|
| switch | 10 | 10 | 1/10（10.0%） | 1.0% | 123.8567 | 178.6114 | 6 |
| terminalblock | 3 | 3 | 0/3（0.0%） | 1.0% | 88.2171 | 169.0774 | 2 |
| woodstick | 10 | 10 | 0/10（0.0%） | 1.0% | 294.2387 | 221.5452 | 6 |
| zipper | 0 | 0 | NA | NA | NA | NA | 0 |

这些 Point 来自 14 个登记组；逐组与逐视角结果分别保存在 `p3_localization_group_summary_private.csv` 与 `p3_localization_item_results_private.csv`。woodstick 的 10 个 Point 命中 0 个，平均中心距也比随机基线差。

## A-I-2/A-I-3：表示与递归学习

预注册主比较 X/cp12：RC-Diff 产品宏 BA 0.6500、宏 AP 0.7620；Global CLS 为 BA 0.5000、宏 AP 0.6884。此 X 切片只有 3 个产品、12 个未来登记组和 21 个二元视角。

| 协议 | 表示 | cp0 BA | cp12 BA | Δ BA | cp0 AP | cp12 AP | cp12 修复 / 原错 | cp12 伤害 / 原对 | 净正确变化 | 二元视角 | BA 有定义产品 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| X | Global_CLS | 0.5000 | 0.5000 | 0.0000 | 0.6443 | 0.6884 | 0/14（0.0%） | 0/7（0.0%） | 0 | 21/24 | 3 |
| X | Global_Patch_Mean | 0.6111 | 0.5556 | -0.0556 | 0.8143 | 0.8063 | 0/9（0.0%） | 2/12（16.7%） | -2 | 21/24 | 3 |
| X | ROI | 0.5056 | 0.4722 | -0.0333 | 0.6304 | 0.6602 | 0/13（0.0%） | 1/8（12.5%） | -1 | 21/24 | 3 |
| X | Context | 0.5667 | 0.5944 | 0.0278 | 0.8120 | 0.8630 | 2/8（25.0%） | 1/13（7.7%） | 1 | 21/24 | 3 |
| X | RC_Concat | 0.6778 | 0.6222 | -0.0556 | 0.6389 | 0.6389 | 0/7（0.0%） | 1/14（7.1%） | -1 | 21/24 | 3 |
| X | RC_Diff | 0.5111 | 0.6500 | 0.1389 | 0.7528 | 0.7620 | 4/13（30.8%） | 0/8（0.0%） | 4 | 21/24 | 3 |
| X | Joint_Global_ROI_Context | 0.5444 | 0.5389 | -0.0056 | 0.6667 | 0.7454 | 2/8（25.0%） | 2/13（15.4%） | 0 | 21/24 | 3 |
| W | Global_CLS | 0.5000 | 0.6875 | 0.1875 | 0.8750 | 0.8750 | 12/15（80.0%） | 3/6（50.0%） | 9 | 21/24 | 4 |
| W | Global_Patch_Mean | 0.5000 | 0.8125 | 0.3125 | 1.0000 | 1.0000 | 6/8（75.0%） | 3/13（23.1%） | 3 | 21/24 | 4 |
| W | ROI | 0.4375 | 0.3750 | -0.0625 | 0.4583 | 0.5833 | 10/16（62.5%） | 4/5（80.0%） | 6 | 21/24 | 4 |
| W | Context | 0.3750 | 0.5625 | 0.1875 | 0.7292 | 0.7292 | 7/9（77.8%） | 5/12（41.7%） | 2 | 21/24 | 4 |
| W | RC_Concat | 0.3750 | 0.5000 | 0.1250 | 0.5833 | 0.6250 | 5/9（55.6%） | 4/12（33.3%） | 1 | 21/24 | 4 |
| W | RC_Diff | 0.3750 | 0.4375 | 0.0625 | 0.5417 | 0.6042 | 7/12（58.3%） | 5/9（55.6%） | 2 | 21/24 | 4 |
| W | Joint_Global_ROI_Context | 0.4375 | 0.5000 | 0.0625 | 0.7292 | 0.7500 | 4/9（44.4%） | 3/12（25.0%） | 1 | 21/24 | 4 |

BA/AP 为产品宏指标；AP 只在有正负两类的产品上定义。Repair/Harm 相对同表示、同 λ 的 D-fit B0；Unknown/N-A 不进入二元分母但保留在覆盖率。所有 checkpoint 使用同一未来集合。完整 286 行 checkpoint 曲线与产品/登记组统计位于 Git-ignored 输出目录。

### X/cp0 与 cp12 产品级 BA

| 产品 | P/A 支持 | Global CLS | Context | RC-Diff | RC-Diff 修复 / 伤害 |
|---|---:|---:|---:|---:|---:|
| sim_card_set | 6/2 | 0.5000→0.5000 | 0.5000→0.5000 | 0.5000→0.7500 | 3 / 0 |
| toothbrush | 3/2 | 0.5000→0.5000 | 0.5000→0.5833 | 0.5000→0.5000 | 0 / 0 |
| transistor1 | 3/5 | 0.5000→0.5000 | 0.7000→0.7000 | 0.5333→0.7000 | 1 / 0 |

RC-Diff 的 4 次修复、0 次伤害涉及 3 个登记组；逐组结果在 `registered_group_metrics_private.csv`，每产品结果在 `product_metrics.csv`。

### X 的 λ 敏感性（仅预定 Global CLS 与 RC-Diff）

| 表示 | λ | cp0 BA | cp12 BA | Δ BA | cp12 修复 / 伤害 |
|---|---:|---:|---:|---:|---:|
| Global_CLS | 0.1 | 0.5000 | 0.5000 | 0.0000 | 0 / 0 |
| RC_Diff | 0.1 | 0.5111 | 0.6500 | 0.1389 | 4 / 0 |
| Global_CLS | 10 | 0.6667 | 0.5333 | -0.1333 | 0 / 4 |
| RC_Diff | 10 | 0.4556 | 0.6222 | 0.1667 | 4 / 0 |

RC-Diff 在 λ=0.1 与 10 的 cp12 都有 4 个净修复；Global CLS λ=10 则有 4 个净损害。该敏感性集合很小，不能据此选择最优参数。

### 来源类别捷径诊断

X/Context-only cp12 BA 0.5944、AP 0.8630，BA 比 Global CLS 高 0.028；同时有 2 次修复与 1 次伤害。W/X 封存未来候选并集的 D-dev 子集中，18 个产品×来源类型单元有 3 个同时含人工 Present 与 Absent（例如 toothbrush/CH、transistor1/BX、transistor1/ZW）。这说明该小开发切片不是完全一一映射，但样本少且类型代码的跨产品语义未必一致，背景/来源捷径仍未排除。来源类型只作 evaluator-only 诊断，不作属性真值或学习器输入。

## 资源与未运行对照

CPU-only，CUDA 禁用、未导入 torch、线程上限 2。特征构造 14.3s；22 条学习轨迹 47.1s；评价 5.3s。每个 λ=1 递归 Ridge 状态为 8413200 bytes（约 8.02 MiB）；所有配置累计更新计时 1.73s。进程 working set 不可用，故不报告总 RAM 峰值。
Patch Bag/MIL：NOT_RUN。没有与 52 个 D-fit 二元标签、固定 W/X tape 及本次 ROI/context 表示完全匹配的已注册 MIL 结果；本轮不另拟合空间 MIL 头。

## 限制与解释

- Novelty ROI 的 Point 定位较弱，woodstick 子集低于随机基线；它可能是上游定位瓶颈。Point 不是区域真值，故不能据此否定冻结特征包含属性信息。定位结果未用于调整 ROI 参数。
- 联合表示中的 z_G 以 Global Patch Mean 实现，因为协议将 Global CLS 列为独立表示且未进一步定义 joint 中的 z_G；这是预先声明的实现解释，不是实验后选择。
- X/RC-Diff 的开发期正信号来自 3 个产品、12 个未来登记组和 21 个二元视角；2 个产品 BA 上升、1 个不变。它值得作为候选表示复核，但不能推为稳定跨产品泛化或因果优势。
- W 是辅助同产品协议，表现与 X 不同，不能与 X 合并。两个协议使用独立状态，但角色存在交叉；不将两条轨迹的样本数相加。
- 同一 sample-key 下视角相关；物理对象独立性未外部证明。P3/D4 开发图像不能进入 D-conf，历史 sealed/HOLD 文件级重叠仍为 UNKNOWN。
- AP/AUC 衡量连续分数排序，Repair/Harm 衡量固定 0.5 阈值预测变化。未来评价为固定探针开发快照，不是完整部署 prequential 指标，也不支持确认性统计推断。

## 决策

**INCONCLUSIVE**。工程与标签隔离检查通过。当前 Novelty ROI 没有显示稳定 Point 定位能力；X/RC-Diff 有可复核但样本很小的开发信号。定位弱、Context-only 可能受背景影响、产品/登记组支持有限且没有独立 D-conf，因此不能确认方向有效，也不能据此判定失败。不得自动启动 A2 或 ECKC。

## 可复现命令

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'
<CONDA_TORCH_PYTHON> scripts\research_d6\p1a_context\test_context.py
<CONDA_TORCH_PYTHON> scripts\research_d6\p1a_context\run_context.py prepare
<CONDA_TORCH_PYTHON> scripts\research_d6\p1a_context\run_context.py run-learning
<CONDA_TORCH_PYTHON> scripts\research_d6\p1a_context\run_context.py evaluate
<CONDA_TORCH_PYTHON> scripts\research_d6\p1a_context\run_context.py report
```

逐视角预测、人工标签、Point、模型状态及完整审计明细保存在 Git-ignored 的 `outputs/research_d6/p1a_context/`。本任务没有 commit/push，不自动推进下一阶段。
