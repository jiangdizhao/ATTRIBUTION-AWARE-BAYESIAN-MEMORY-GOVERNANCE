> 安全归档副本：原始报告保留在本地且未修改。此副本移除了本机路径、受保护身份/逐事件哈希及私有运行产物路径；保留报告中的算法、协议、聚合结果、负结果和限制说明。

# LP-M1-W1-R1：Real-IAD P0 真实实验结果

**日期：** 2026-12-02（Australia/Sydney）
**状态：** 两个获准 source-side 产品的流、查询反馈、封条及封条后评估均已完成。
**协议定位：** 冻结的 November-protocol-adapted P0；不是对历史 query tape 的精确复现。
**工作区：** [本机路径已移除]。未提交或推送变更。

## 1. 执行结论

本轮在 `porcelain_doll` 和 `sim_card_set` 上完成真实 Real-IAD P0 流程。每个产品使用 4 张正常 Support、64 张独立正常 C64 校准记录、完整五相机测试对象流，以及预先冻结的 113 个查询事件。B0、B1、B2 对每个测试对象的五个视图全部评分后才封存该对象组；查询标签只在对应组封存后披露，完整测试标签只在全流封存后投影到评估器。

在两个产品上，B1 的 Mask 正向重叠门控都提高了 AUROC/AP 并降低了 BER；同时 FPR 略有上升。B2 与 B1 的结果完全相同，且两个产品均没有触发一次 Type 地址合并拒绝，因此本轮没有测到地址约束的实际增量。结果是两个获准 source-side 产品上的初步证据，不能外推为跨产品结论，也不能声称为历史协议的严格复现。

## 2. 范围与冻结

产品选择来自 2026-12-01 P0 readiness audit。候选按冻结的字典序规则执行前两个可执行产品：`porcelain_doll`、`sim_card_set`。选择在读取产品性能、缺陷比例、Mask 或 Type 之前冻结，没有使用候选结果挑选产品。

本轮某个先前 `porcelain_doll` 运行的 journal / private-feedback 收据不完整，且没有可用的历史 query-role tape 导出。因此在查看任何本轮结果前冻结新的、独立于流顺序的 query tape，并将协议标记为 `protocol_adapted_P0`。该选择明确保留为偏离项，不宣称历史复现。

| 冻结项 | 设定 |
|---|---|
| Support / C64 | 各 4 / 64 张正常训练视图；支持组、C64 组及测试组身份互斥；Support 和 C64 seed 0 |
| 测试流 | 每个对象组含 C1–C5 五个视图；流顺序 seed 0 |
| 查询 | `floor(0.03 × 测试视图数)`；两个产品均为 113；独立 query seed 42；每个对象组最多查询一个视图 |
| 查询位置覆盖 | 10 个流位置分位箱均至少有一个查询；完整计数见冻结 protocol receipt |
| 分支 | B0 二值 Gaussian signed C1；B1 加入 queried-defect Mask 正向重叠门控；B2 在 B1 基础上仅对双方均有显式绑定且 Type 不相交的最近同号合并拒绝，随后走原生插入/替换，不另搜第二近 Anchor |
| 记忆与校准 | 三分支使用相同冻结初始状态；固定 Support bank；C64 不插入在线记忆；每次合法反馈按冻结规则重校准 |
| 封存 | 每个组先评分全部五视图并写组封条，再揭示该组查询；全流封存后才读取测试标签生成评估 |

输入数目：`porcelain_doll` 为 1,210 张训练视图、242 个训练组、3,790 张测试视图、758 个测试组；`sim_card_set` 为 1,245 张训练视图、249 个训练组、3,785 张测试视图、757 个测试组。每个产品只读取所选 68 个正常训练记录的标签；未选训练记录的标签读取数为 0。

## 3. 模型、原生来源与实现

- 环境：`torch` conda 环境，本机可执行路径已移除；PyTorch `2.0.1+cu117`，CUDA `11.7`，NVIDIA RTX 3090 Ti。未使用 `dinov3` 环境。
- 编码器：DINOv2 ViT-L/14 Reg4，FP16；读取层 `[5, 11, 17, 23]`，共享 4096 维特征流。Checkpoint SHA-256：`36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`。本地 Hub 代码树 SHA-256：`7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`。
- 固定 C0 Support bank：8,192 个原型，4096 维 FP16，64 MiB；每分支 C1 容量 1,024。
- 最终 C1 均达到 1,024 容量；正常写入器分配状态为 `porcelain_doll` 5,193,792 字节、`sim_card_set` 4,407,360 字节，均低于冻结的 2 GiB 上限。B3/C64 重校准回执数为 `porcelain_doll` 113、`sim_card_set` 111。
- 原生来源固定为前作 commit `45f9ba81437003b519d1f217ba3268a5d2f13201`。只从 Git 对象读取并隔离 vendor 六个精确源文件；逐文件 Git blob 与 SHA-256 收据见 `vendor_manifest.json`（本地封存产物；不随仓库同步）。没有在旧仓库写入或修改源文件。
- 首 20 个对象组的 100 个 B0 视图均通过原生数值 parity：`porcelain_doll` 最大 patch-delta 误差 `1.18e-7`，`sim_card_set` 为 `7.82e-8`；相应最大 score 误差约 `2.18e-7` 和 `5.96e-8`，均低于冻结的 `1e-4` 门限。全程状态 shadow 的最大数值差约 `1.19e-7`。

PyTorch 提示本机未安装 xFormers，scaled-dot-product memory-efficient attention 路径可能非确定。因而这里报告运行收据和数值容差，不声称跨硬件或重复运行逐位相同。

## 4. 测试评估

评估单位是 Real-IAD 五视图对象组。组分数为五个视图分数的最大值；二值预测规则为 `group_max_score >= branch_threshold`。对象组标签为五视图二值标签的最大值。AUROC/AP 使用组级连续分数，BER/FPR/FNR 使用上述固定阈值判定。

### porcelain_doll（758 组：517 阳性、241 阴性）

| 分支 | AUROC | AP | BER | FPR | FNR | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.8305 | 0.9140 | 0.2580 | 0.3651 | 0.1509 | 439 / 153 / 88 / 78 |
| B1 | 0.8924 | 0.9453 | 0.2287 | 0.3859 | 0.0716 | 480 / 148 / 93 / 37 |
| B2 | 0.8924 | 0.9453 | 0.2287 | 0.3859 | 0.0716 | 480 / 148 / 93 / 37 |

B1/B2 相对 B0：AUROC `+0.0619`、AP `+0.0313`、BER `−0.0293`；修复 74 个 B0 错误组，造成 38 个 B0 正确组转错。TP 增加 41，FN 减少 41；FP 增加 5，TN 减少 5。

### sim_card_set（757 组：508 阳性、249 阴性）

| 分支 | AUROC | AP | BER | FPR | FNR | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.9405 | 0.9711 | 0.2024 | 0.3655 | 0.0394 | 488 / 158 / 91 / 20 |
| B1 | 0.9569 | 0.9787 | 0.1966 | 0.3775 | 0.0157 | 500 / 155 / 94 / 8 |
| B2 | 0.9569 | 0.9787 | 0.1966 | 0.3775 | 0.0157 | 500 / 155 / 94 / 8 |

B1/B2 相对 B0：AUROC `+0.0164`、AP `+0.0077`、BER `−0.0058`；修复 27 个 B0 错误组，造成 18 个 B0 正确组转错。TP 增加 12，FN 减少 12；FP 增加 3，TN 减少 3。

两类产品的 FNR 均下降，但 FPR 均上升；因此更合适的结论是本轮两品类上观察到 BER/AUROC/AP 改善并伴随错误类型转移，而不是无代价的全面提升。

## 5. 查询证据、Mask 与地址约束

| 产品 | 已披露查询 | 正常查询 | queried defect | 有效完整 Mask | Binary fallback | 类型绑定缺陷事件 | B2 地址拒绝 |
|---|---:|---:|---:|---:|---:|---:|---:|
| porcelain_doll | 113 | 77 | 36 | 36 | 0 | 36 | 0 |
| sim_card_set | 113 | 57 | 56 | 56 | 0 | 56 | 0 |

本轮仅对查询到的缺陷读取 Mask / Type。所有 queried defect 的有效 Mask 都完成了 28×28 patch-grid coverage 审计，没有缺失/无效回退。`porcelain_doll` 的 36 个缺陷反馈累计 249 个正覆盖 patch，其中 191 次 Top-32 相交；Mask 将原生候选数从 3,616 减少 961。`sim_card_set` 的 56 个缺陷反馈累计 443 个正覆盖 patch，其中 402 次 Top-32 相交；候选减少 1,390。未查询缺陷的 Mask/Type 没有读取或传播。

尽管地址分支在两个品类都收到类型绑定的缺陷证据，B2 都没有遇到满足冻结拒绝条件的原最近同号合并，因此拒绝数为 0，B2 的所有指标与 B1 相同。地址约束的触发与效果仍属 **未测得/不确定**，不能用本轮结果宣称其有效或无效。

按五视图标签聚合后，`porcelain_doll` 有 446 个视图标签不一致对象组，`sim_card_set` 有 160 个。组级“任一视图阳性即对象阳性”是本报告的冻结评估定义；它与逐视图指标不同。

## 6. 完整性、封条与预算

两产品均有完整的 758 / 757 个对象组封条、每组 15 行（3 分支 × 5 视图）预测、113 条查询披露、113 条 private-feedback 收据及 339 条分支更新收据。组级预测文件不含标签、Mask 路径或 Type 字段。完成后只读复核发现两产品的预测、组封条、反馈、披露、角色清单与 query tape 哈希均与终封条相符。

| 产品 | 组数 | 视图数 | 预测行数 | Query tape SHA-256 | Final seal SHA-256 | Evaluation SHA-256 |
|---|---:|---:|---:|---|---|---|
| porcelain_doll | 758 | 3,790 | 11,370 | `[运行或身份哈希已移除]` | `[运行或身份哈希已移除]` | `[运行或身份哈希已移除]` |
| sim_card_set | 757 | 3,785 | 11,355 | `[运行或身份哈希已移除]` | `[运行或身份哈希已移除]` | `[运行或身份哈希已移除]` |

本任务累计 GPU 计费上界为 **1,253.26 秒（20 分 53 秒，0.348 小时）**，包含先前 smoke、恢复尝试、模型加载及两产品完成流，约占冻结 8 小时上限的 4.35%。`campaign_manifest.json` 状态为 `SEALED_COMPLETE`。

## 7. 恢复记录与偏离

恢复期间发现并保留了以下失败收据，没有抹除或重写已完成的预测流：

1. 两次早期 runner 错误分别是 `score()` 返回值解包方式错误及调用不存在的 `native.corrected_score`；均发生在有效反馈前。
2. 一次早期 query tape 与 stream 共用随机数流，使查询集中在测试流尾部；在反馈前停止。之后冻结独立 query seed 42，两个产品的 10 个流位置分位箱均有查询。
3. 一次失败尝试在首个查询组封存后披露了一个正常二值标签，随后在计时器辅助函数参数冲突处中止，未写入反馈更新。最终 tape 复用了同一事件 ID `[运行或身份哈希已移除]`；其标签为正常，未读取 Mask/Type。最终产品内仍为 113 个唯一 tape 事件；跨失败尝试重复披露的这一项已记录在累计预算和各运行清单中。
4. `porcelain_doll` 完整流已产生 758 组封条、11,370 行预测、113 次反馈和 339 条分支更新，但最初收尾断言少乘了三分支，误把每组应有的 15 行当成 5 行。修正后对现存封条做完整校验，没有重跑流；再发现并修复 evaluator 将事件 ID 键集合与路径键集合比较的收尾错误。该 evaluator 错误发生在全流终封条写入之后；更正后在封条后完成标签投影和评估。

以上偏离均有 campaign / failure / continuation 收据。跨失败尝试的重复标签披露不是隐藏的“新查询”；预算中的 replay event ID 已明确记录。对最终 113 个查询事件而言，每个都有唯一的最终反馈与三条分支更新收据。

## 8. 产物索引

主运行目录：本地封存运行产物（目录名与路径不随仓库同步）

- 冻结与运行：`protocol_freeze.json`（本地封存产物；不随仓库同步）、`category_freeze.json`（本地封存产物；不随仓库同步）、`model_runtime_receipt.json`（本地封存产物；不随仓库同步）、`vendor_manifest.json`（本地封存产物；不随仓库同步）。
- 总结与预算：`campaign_manifest.json`（本地封存产物；不随仓库同步）、`campaign_evaluation.json`（本地封存产物；不随仓库同步）、`prior_attempt_budget.json`（本地封存产物；不随仓库同步）、`campaign_failure_receipt.json`（本地封存产物；不随仓库同步）。
- 每产品目录分别包含 `role_manifest.json`、`query_tape.json`、`feature_manifest.jsonl`、`sealed_predictions.jsonl`、`group_seals.jsonl`、`query_disclosures.jsonl`、`private_feedback_receipts.jsonl`、`branch_update_receipts.jsonl`、`final_seal.json`、`evaluation.json`、`per_group_scores.csv` 与 `run_manifest.json`。例如 `porcelain_doll/final_seal.json`（本地封存产物；不随仓库同步） 和 `sim_card_set/evaluation.json`（本地封存产物；不随仓库同步）。
- 执行代码位于 [`scripts/research_abmg/m1w1`](../../scripts/research_abmg/m1w1/)。

## 9. 结论与适用范围

在两个冻结的 source-side 产品中，B1 Mask 正向重叠门控得到方向一致但幅度不同的改善，并增加少量假阳性；这是本轮最直接的真实数据发现。B2 地址拒绝条件未触发，地址约束的真实增量仍未验证。两产品属于有限类别样本，当前结果不包含置信区间或独立重复运行，不足以支持普遍化或显著性主张。

本轮没有运行 M1-R、D-conf、Mint/PCB 或受保护 outer target，也没有扩展到冻结的两个产品以外。下一步研究决策应基于本报告和封条审阅后另行授权；本次执行到此结束。
