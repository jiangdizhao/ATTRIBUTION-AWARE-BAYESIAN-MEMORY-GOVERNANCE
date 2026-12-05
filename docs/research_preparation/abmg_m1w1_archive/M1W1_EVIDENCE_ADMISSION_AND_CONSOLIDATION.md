> 安全归档副本：原始报告保留在本地且未修改。此副本移除了本机路径、受保护身份/逐事件哈希及私有运行产物路径；保留报告中的算法、协议、聚合结果、负结果和限制说明。

# LP-M1-W1：丰富证据准入与地址约束巩固实验

**日期：** 2026-12-02（Australia/Sydney）
**状态：** 合成机制验证通过；真实 P0 实验 **BLOCKED**。
**范围：** 只完成隔离适配、CPU 合成 parity/协议测试及三分支合成比较。没有进入 M1-R、M2 或其他研究路线。

## 1. 执行结论

本任务授权了一个有限的 Real-IAD P0 研究包，但要求先从“当前研究已明确获准的 source-side 类别、可恢复 P0 轨迹、合法输入身份”交集中冻结字典序前两类。交接所指的 `P0_Joint_Research_Readiness_Audit_2026-12-01.md`（期望 SHA-256 `[运行或身份哈希已移除]`）不在 ABMG 工作区、Downloads 或指定恢复归档位置；本地也没有本轮类别白名单、逐类 P0 身份和授权 tape 清单。因此合格类别数是 **UNKNOWN**，不是零。本轮没有猜选产品，也没有读取 Real-IAD 图像、特征、Binary/Type 标签、Mask 路径或像素。

同时，前作工作树虽然 HEAD 符合指定提交 `45f9ba81437003b519d1f217ba3268a5d2f13201`，但两个所需源文件的工作树内容与该提交不一致：`r6_capacity1024_audiojack_runner.py` 和 `test_phase3_AIF_simplified_v22.py`。精确 Git 对象已按 SHA 记录；Fail-closed 源门因工作树差异返回 **BLOCKED**。没有从 dirty checkout 导入模块、复制前作项目或运行旧 v22 CLI。

按任务要求完成了不依赖真实数据的部分：写入候选准入/Anchor 生命周期适配器、Mask 几何审计、类型来源记录、确定性的类别冻结器、固定 tape 的五视角 group-atomic 合成 runner 和 B0/B1/B2 合成 fixture。最终测试为 **12 passed**。这属于接口及公式级工程验证，不是原生 Real-IAD B0 parity，也不是实际产品上的科学比较。

## 2. 源码适配与冻结版本

ABMG 工作区分支为 `stage3-eg-famar-execution`，HEAD `bce756d1f04e37b9b269cde3e3715a6152fab68a`。前作分支/HEAD 与任务 pin 相符。前作相关文件的 Git blob 与原始 SHA-256、当前工作树是否吻合记录在 [`source_pins.json`](../../scripts/research_abmg/m1w1/source_pins.json)；本轮新代码 SHA-256 记录在运行目录的 `workspace_code_hashes.json`。

- [`core.py`](../../scripts/research_abmg/m1w1/core.py) 实现 32 候选限制、有效 Mask 的正像素交集、未知来源保留、稳定 Anchor ID、来源组/时序排除和 signed Gaussian 读出诊断。
- [`native_writer.py`](../../scripts/research_abmg/m1w1/native_writer.py) 接受冻结 C1 的 Top-32 特征与 dN 输入，按 pinned C1 的 β/outcome/patch 权重和 dN 准入配方生成候选。B1/B2 的 Mask 过滤先于原 dN 准入；二者使用相同输入和写入配方。
- [`eligibility.py`](../../scripts/research_abmg/m1w1/eligibility.py) 只接受权限及身份字段，拒绝将 AUROC、缺陷比例、Mask 数等结果字段用于产品挑选。
- [`runner.py`](../../scripts/research_abmg/m1w1/runner.py) 先对五个视角全部预测并封组，再向固定 Binary tape broker 揭示已购买反馈；evaluator 标签只在全流封存后投影。

B0/B1 遵循原 signed Gaussian 核的距离、带宽、κ、β、同号合并和容量替换语义。B2 只在原最近同号合并对象与新候选双方均有明确绑定 Type、且 Type 集合不相交时拒绝该合并；随后走原插入/替换，不搜索次近 Anchor。所有分支都记录 Type 来源事件和 Unknown 来源事件；未定位的整图 Type 不广播给 patch，负锚不获 Defect Type。

## 3. 合成 parity、时序与三分支结果

最终 CPU fixture 使用 **8 个虚构物件组、40 个视角、3 个虚构固定 tape 事件**（2 个 Defect、1 个 Normal）；分支共享固定阈值 0.20 和不变的合成正常状态。两条模拟 Defect 反馈各提供一个有效 28×28 Mask，其中 Top-32 外仍有异常覆盖；第二条的 Top-32 覆盖仅 `0.0001`，验证准入不设 50% 高覆盖门。所有预测组均在 evaluator 标签投影前封存。

下表指标以虚构物件组为单位，只验证输出和诊断通路，**不得解释为 Real-IAD 或研究效果**。

| 分支 | AUROC | AP | BER | FPR | FNR | 合成 Anchor 数 | 合并拒绝 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Binary Gaussian C1 | 0.5625 | 0.6042 | 0.2500 | 0.2500 | 0.2500 | 3 | 0 |
| B1 Rich non-addressed | 0.5000 | 0.7321 | 0.2500 | 0.0000 | 0.5000 | 2 | 0 |
| B2 Type-addressed merge constraint | 0.5000 | 0.7321 | 0.2500 | 0.0000 | 0.5000 | 3 | 1 |

合成机制计数：B1/B2 各有 2 个模拟有效 Mask、2 个 Top-32 正覆盖候选，过滤掉 2 个原可写候选，零有效写入事件为 0。完整网格覆盖合计 2.0，Top-32 覆盖 0.2501，网格其余部分 1.7499；这来自人工构造的 fixture，不是数据集统计。B1 将两种模拟 Type 合并到同一 Anchor；B2 对原最近的异 Type 合并拒绝 1 次并插入新 ID。B1 与 B2 的 8 组平均分数差约 `3.35e-8`，正确性差为 0；这只说明 fixture 能激活分支规则，不能估计实际增量。按预设 `0.01` 分数贡献门槛，合成预测中有意义的正负同时激活为 0。

逐 patch 的净修正、正/负分子、共同分母、正/负归一化贡献及抵消量都随预测收据保存。12 个测试覆盖：Gaussian 公式级数值 parity、未启用地址约束时 metadata 不改变分数、Mask 任意正交集及 Top-32 边界、Mask 无交集/回退、Type 显式绑定、B1 合并、B2 不搜索替代 Anchor、ID 生命周期/容量替换、当前/未来/同组 Anchor 排除、placeholder Mask 拒绝、封组后反馈和全封存后 evaluator 投影、类别盲选。

首轮有 1 项合成测试失败：Mask 几何守卫错误地用 448 输入尺寸校验 14 像素网格；已改为验证 392 crop / 28 网格。失败及修复记录在 `initial_test_failure_repair.md`；最终 `pytest_results.xml` 为 12 项通过。

## 4. 真实实验状态与缺项

| 要求 | 本轮状态 |
|---|---|
| 冻结两个获准 source-side 产品 | **未冻结**：类别授权/身份交集清单缺失；不得以历史性能、Mask 数或缺陷比例替代。 |
| 4 张 Support、64 张 C64、P0 stream、历史 F-B tape | **未逐类核验**；M0 的 hash 级历史记录不等于本轮产品授权或可读取的 tape 导出。 |
| checkpoint 文件/本地模型收据和 DINOv2 权限 | 本轮未读取本地权重或加载模型；任务环境指定 `torch`，未使用 `dinov3`。 |
| Mask path/存在性/解码/尺寸/crop 后区域及 Type 绑定 | 真实记录均未读取；真实统计为 **NOT MEASURED**。提供了逐文件审计函数并用合成 PNG 测试占位 Mask 拒绝。 |
| Real-IAD B0 20 组 parity、必要扩至 200 组 | **NOT_RUN**。公式级 CPU parity 通过，不能替代封存收据上的原生 B0 parity。 |
| Real-IAD B0/B1/B2、AUROC/AP/BER/FPR/FNR、repair/harm | **NOT_RUN**；没有真实产品结果。 |
| GPU 与标注资源 | GPU 使用 0 小时；未启动 CUDA、未载入模型；新增人工标注 0 小时。全局剩余 GPU 余额仍 UNKNOWN。 |

真实运行的具体阻塞是：缺少前述 P0 审计/逐产品白名单和 P0 身份/tape 权限清单；精确 pin 的两个前作工作树文件不匹配，源守卫拒绝 runtime；全局 GPU 剩余额度未登记。需在运行前提供类别与逐类身份/权限哈希、可控只读 tape broker 输入，以及精确 pin 的干净最薄源快照，并确认预算余额不超过本任务 8 小时上限。本轮不通过扩大全库审计或访问类别示例来绕过这些门槛。

## 5. 产物与最终判定

完整输出保留在本地封存目录。其中 `m1w1_attempt_manifest.json` 列出 60 项运行产物 SHA-256；`eligibility_gate.json` 记录未选择任何真实产品及其原因；`source_gate.json` 记录冻结提交吻合但两个工作树文件阻塞；最终合成 fixture 保存逐事件预测、封组、模拟 evaluator 投影、写入收据和汇总，均不随仓库同步。

**结论：** 丰富 Mask 准入与 Type 约束合并的代码路径已在合成输入上激活并通过测试；真实前作 P0 适配 parity 与产品机制比较仍为 **BLOCKED/NOT_RUN**。当前没有证据回答合法 Mask 是否改善真实空间信用、Type 地址约束是否带来独立检测增益，或真实记忆干扰/容量代价。B2 的真实激活与效果 **INCONCLUSIVE**。完成本轮后停止；不自动启动 M1-R、M2、证据撤销或更多算法。
