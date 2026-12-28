## Direction A A-I-R1 ?????????2026-12-16?

- **???** ???????????? P3 Point ???????????????? `INSUFFICIENT EVIDENCE`??????????????
- **G1C?** ???? `G1C_COMPLETE_DEV` ???G+C ? 2 ???/0 ?????? A-I-R1 ???????
- **A-I?** ?? `INCONCLUSIVE`??? X/RC-Diff A-I ?????????????
- **A-I-R1?** X/cp12 ? 54 ? D-fit?52 ???????12 ??????7P/5A?? 24 ??????21 ??????12 ?????3 ??????? A0 No-update?A1 Intercept-only?A2 1-NN ? A3 Recursive Ridge??????? BER ??? 0.5000?0.5000?0.5417?0.3333?A3 ?? A0 ?? 4??? 0?A2 ?? 7??? 5?????????????? W?
- **??/?????** A1 ??????????????A3 ?????? 0.11224?????? 1.6e-5?A3 ? 31 ?????????? 1 ?????????????????? A3 23/24 ??????????????????????
- **Point?** 23 ? P3 ?? Present Point ?? 14 ?????Novelty Top-1/4/8 ?? 1/23?2/23?4/23???????????? 1.0%?3.95%?7.75%?Point ???????????????????????????????????????
- **????????** ???????? E2-A1 102 ?????? P3/G1C ?????????????????? 0????????????????????????? 3 ????????? source-side ????????? DINOv2 ???????????????????????????????????????
- **?????** ??????? P1B ???? SHA ??? Stage A ?? SHA ???13 ? A3 ???????? A-I ?????????????? 4.64e-12???????????????
- **???** `docs/research_preparation/p1a_r1_mechanism/`??????Point ????????????????????????Point ???????????? local-only??? Git-ignored ???

## ABMG M1-W2-R1 最新状态（2026-12-16）

- **M1-W1-R1：** 两个授权开发产品的既有实验已完成并封存；本轮未重跑。
- **M1-W2 历史封存分析：** 旧结果的共用阈值重分类已完成，继续作为历史参照。它不等于 Mask-vs-Count 主比较。
- **M1-W2-R1 匹配实验：** `20261216_01` 已在 `porcelain_doll` 与 `sim_card_set` 完成四臂同流并 `SEALED_COMPLETE`。实验身份为 **R2 — NEW_MATCHED_DEVELOPMENT_RUN**。旧 R1 数值没有混入本次主端点；不声称严格历史重建。
- **主比较：** `B-mask-fixed` 对 `B-count-fixed` 已可估计并已执行。等产品宏平均对象组 AUROC 差为 **+0.012975**，配对 25 组 circular moving-block bootstrap 95% CI 为 **[+0.007078, +0.019306]**。两产品点估计均为正；sim_card_set 产品区间跨零。
- **科学判定：** 支持这条冻结双产品开发流中固定 `β(E)` 规则下的有限空间排序增量。独立校准后宏平均 BER/FPR 对 Mask 不利，硬判定表现对阈值日历敏感；不据此声称稳健部署收益或跨产品普遍效果。
- **状态与数据：** C0 normal memory 为四臂共享的正常状态轨迹；C1 signed correction bank 是各臂独立的正负纠正记忆。全局封存前未读测试标签，未读 Type/未查询 Mask；92 个已查询缺陷 Mask 均有效。20 个特征/派生缓存文件及 18 个 C0/C1 快照校验通过。逐行预测、标签关联、Mask、特征、快照仅本地 local-only。
- **归档：** [M1-W2-R1 归档索引](research_preparation/abmg_m1w2_r1_archive/README.md)、[完整报告](research_preparation/abmg_m1w2_r1_archive/M1W2_R1_MASK_VS_COUNT_REPORT.md)及[缓存合同](research_preparation/abmg_m1w2_r1_archive/REPLAY_CACHE_CONTRACT.md)。本轮到此停止，没有启动其他研究任务。

## Direction A 可行性更新（2026-12-16）

- **G1C：** `G1C_COMPLETE_DEV`。开发评价中的 G+C 有 2 次修复、0 次伤害，两次修复均来自 `terminalblock` 的负锚；G1C 距离差回放因 D-cal 有限阈值无正修复而选择 `Never Reuse`。这是有限开发结果，不是本轮关系更新与 1-NN 配对比较。
- **A-I：** 仍为 `INCONCLUSIVE`，只支持小样本开发观察。
- **A-I-R1：** `PROPOSED / NOT_RUN`；未找到独立执行结果。
- **Relation vs NN：** 可行性核查已完成；主配对实验未执行。核查范围为已授权 E2-A1/A-I 的 102 项特征缓存及先前 P3/G1C 开发曝光记录，不是对底层全部数据集的普查。在此范围内，可用未曝光目标产品数为 **0**。A-I X 与 G1C/P3 目标产品均已用于既有开发评价，不能重新包装为独立确认。
- **结论：** `INSUFFICIENT EVIDENCE`。这是当前数据曝光、标签与缓存不足的结论，不是算法失败。
- **恢复条件：** 事前冻结与拟合、反馈、选参产品隔离的多个新目标产品及登记组；取得相同 DINOv2 特征缓存和具备正负支持的人工属性标签；为典型正例与近边界负例固定可追溯的盲选依据；在查看新目标结果前约定最小实际改善和伤害容忍界。详细事实与拟议协议见 [可行性报告](research_preparation/p1a_relation_vs_nn/RELATION_VS_NN_FEASIBILITY_REPORT.md) 和 [实验方案](research_preparation/p1a_relation_vs_nn/EXPERIMENT_PROPOSAL.md)。

## ABMG M1-W2 更新（2026-12-16；R1 重建执行前历史状态，现由上方最新状态取代）

- **M1-W1-R1：** 两个获准产品已完成并 `SEALED_COMPLETE`；使用 protocol-adapted P0，不是严格历史 query-role tape 复现。
- **已完成分析：** 对旧 R1 B0/B1/B2 封存分数的共用 B0 阈值重分类，以及各自原 R1 阈值日历的聚合参照核对。终封与文件摘要校验通过，旧自有阈值混淆汇总复现通过。这是历史参照后分析，不是新实验。
- **M1-W2 主比较：** B-mask-fixed vs B-count-fixed 尚未执行；现有缓存不能恢复两臂同事件候选映射、可重建的 C0/C1 状态和所需分数。因此主比较目前 **NOT_ESTIMABLE**，特别是不能用 B0 vs B1 历史表替代。
- **科学判定：** **INSUFFICIENT EVIDENCE**。现有 B0/B1 仅用于解释历史评分/阈值取舍，不能据此支持或排除空间位置增量，也不构成等效证据。
- **状态边界：** C0 normal memory 是候选基准及共同正常更新轨迹；C1 signed correction bank 独立保存正负校正写入。两者不合并解释。恢复主比较至少需要逐候选分数/顺序/特征、已查询 Mask 对候选的覆盖、可重建的 C0 初态和正常更新输入、C1 初态及原 β(E)/写入参数；独立校准还需新臂在原触发点的 C64 输入。不得重新编码特征、解封数据或扩大访问范围。
- **归档：** [M1-W2 归档索引](research_preparation/abmg_m1w2_archive/README.md)、[完整报告](research_preparation/abmg_m1w2_archive/M1W2_MASK_VS_COUNT_REPORT.md)及[重放要求](research_preparation/abmg_m1w2_archive/REPLAY_REQUIREMENTS.md)。底层逐行运行资料仍为 local-only。

## 最新研究状态（2026-12-06）

**当前有效战略计划：** [Last Paper 四个月计划 v1.2](Last_Paper_Four_Month_Research_Execution_Plan_2026-11_to_2027-02_v1_2.md)。Direction A 与 ABMG 是并行研究路线，各自遵循已批准的范围和数据权限。

- **P1-A：** 准备报告记录为 CONTRACT_PREPARED / FEATURE_DERIVATION_HOLD。后续 A-I 获准复用已有特征缓存进行 CPU 开发实验；这没有授权重新提取特征，也没有解除确认集限制。
- **A-I：** INCONCLUSIVE；目前是小样本开发证据，不是独立确认或跨产品泛化确认。参见 [P1-A 准备报告](research_preparation/p1a_context_a_i/P1A_CONTEXTUAL_EVIDENCE_PREPARATION.md)、[A-I 报告](research_preparation/p1a_context_a_i/AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md)和[Direction A 归档索引](research_preparation/p1a_context_a_i/ARCHIVE_INDEX.md)。
- **M0：** 已恢复前作来源与运行收据并完成代码核对；严格历史重跑仍为 NOT_RUN。
- **M1-W1-R1：** 两个获准产品的实验记录为 SEALED_COMPLETE，协议为 protocol_adapted_P0，不是历史 query tape 的严格复现。B1 在两产品上提高 AUROC/AP、降低 BER，同时 FPR 上升；B2 与 B1 指标相同，Type 地址合并拒绝为零，故本轮没有测得独立地址机制增益。
- **M1-W1 Synthetic：** 合成机制报告记录测试通过；不构成真实数据效果证据。

ABMG 最新材料： [M0 报告](research_preparation/abmg_m1w1_archive/M0_PREVIOUS_PAPER_BASELINE_RECOVERY.md)、[M1-W1 Synthetic 报告](research_preparation/abmg_m1w1_archive/M1W1_EVIDENCE_ADMISSION_AND_CONSOLIDATION.md)、[M1-W1-R1 报告](research_preparation/abmg_m1w1_archive/M1W1_R1_REAL_DATA_EXPERIMENT.md)、[聚合结果](research_preparation/abmg_m1w1_archive/campaign_metrics_summary.json)和[ABMG 归档索引](research_preparation/abmg_m1w1_archive/ARCHIVE_INDEX.md)。

**后续状态：** A-I-R1 与 M1-W2 均为 PROPOSED / NOT_RUN。此状态段是最新进度入口；下方历史主体保留原样，不再单独作为最新进度的唯一依据。本次更新没有新增实验、数据访问或资源授权。

# Last Paper — Current Research Handoff

**Updated:** 2026-11-13  
**Branch:** `stage3-eg-famar-execution`  
**Current plan:** [Four-month execution plan v1.1](Last_Paper_Four_Month_Research_Execution_Plan_2026-11_to_2027-02_v1_1.md)  
**Research window:** 2026-11-01 through 2027-02-28.

## Read this first

**A_CONTINUE_FEASIBILITY.** A remains the priority. Complete its existing feasibility work until there is enough evidence for a defensible positive, negative or inconclusive judgment. Do not terminate A because ABMG has been added, because the discussion questions novelty, because one implementation fails, or because a calendar checkpoint arrives before sufficient evidence.

**ABMG_ALTERNATIVE_PLANNED.** ABMG is a concrete conditional alternative, not an automatically activated second project. Its retained question is how authorized region/attribute/context evidence should update and govern persistent correction state. The specific failed beta-VAE, 32-D sidecar and E4 implementations do not refute the entire principle. Bayesian decision value must be separated from the value of selective correction itself.

**D6_HEADROOM_PROTOCOL_PREPARATION / EXPERIMENT_HOLD.** The current user request authorizes revising and committing planning documents, not launching experiments, extending annotation, accessing additional data or opening sealed sets. C is a conditional evidence-value alternative; B (dynamic Schema/rule revision) remains deferred.

## Latest reported evidence: source boundaries

The uploaded `Last_Paper_D6_Research_Handoff_2026-11-12.docx` reports completed D4-Lite, D4B and D5R-P2 V2 annotation pilots. V2 contains 58 presentations, 48 unique images, 24 sample-key groups and six products; blind repeats agree in 8/10 pairs. First labels: 25 Present, 19 Absent assessable, four Unobservable/uncertain. Physical independence remains INFERRED; the two views of one sample-key are not independent future objects. The source images were test-origin pilot exposures. These are handoff-reported facts, not newly recomputed CSV results in this documentation commit.

The user reports a recent first-paper signed-correction contribution beyond dynamic normal memory. Preserve this as USER_REPORTED until the exact configuration, outputs and code are audited. Whole signed-bank gain, defect-only gain and attributed-update increment are different claims. Do not import unrelated Calibration Gate0 results into the current Last Paper status.

## Changes to A that must be preserved

- Rich supervision may include binary, type, region/mask, attribute judgment, attribute-region binding and explicit context/relations. Each field needs authority, reveal time and cost; normal images do not imply every attribute is absent.
- Multiple anomalies can coexist, including in one region. A correction to abrasion cannot erase contaminant evidence. A combined anomaly mask does not identify which region belongs to which attribute.
- A1 applicability is regional, attribute-specific and contextual; A2 may update a lightweight shared head; A3 audits shared/local responsibility. Independent state writes do not automatically guarantee independent behavior, especially with shared normalization, routing or eviction.
- Context can be read broadly while writes remain evidence-specific. Product ID must not become a hidden answer. Visually distant means different appearance, not an unobservable blurred image.
- Fewer questions is assessed at comparable verified reliability and cost. Distinguish rate targets from budget ceilings, budget exhaustion from learning, and diagnostics from actual closed-loop savings. Do not silently restore forced warm-up queries.
- Small stable benefits, error-propagation control or human-cost savings can be meaningful. Freeze the main contribution/metric path before examining candidate outcomes; never switch endpoints to rescue an unsuccessful registered claim.

## Next preparation, not an execution command

Continue **LP-D6-P0**: reconcile authorized D-fit/D-dev/future-evaluation groups, V2 labels, exposure ledger, feature/cache interfaces, fixed feedback fields, cost semantics and the No-update/online-head/recursive-ridge/context-prototype/CB2M baselines. Add the v1.1 scope and evaluation safeguards without restarting the entire annotation pilot or waiting for a complete multi-anomaly system before assessing the current single-attribute feasibility.

ABMG's M0/M1/M2 packages are specified in the plan but NOT_RUN. Any activation needs a separate bounded contract and a resource allocation that does not silently displace A. Existing Target/Probe/Mint/PCB/Calibration restrictions remain unless explicitly changed by the researcher.

## Historical records and repository integrity

Pre-revision remote HEAD was independently read as `561dfdf091e9b7b80da5688c88ed85583bef852a`; it is the documentation parent, not a claim about the user's current Windows working tree. The previous handoff is preserved unchanged at [archive/STAGE3_CURRENT_HANDOFF_2026-10-23.md](archive/STAGE3_CURRENT_HANDOFF_2026-10-23.md), original blob `ba73c3e3838e1882394bf6cda297af67e4ab307f`. Its P0 next-action commands are historical and are not instructions to run now.

This revision changes planning/entry documents only. No source code, folds, runtime manifests, data, experiments or historical results were changed. Consult [release record](PLAN_RELEASE_v1_1_2026-11-13.md) for the exact full-plan/DOCX checksums and artifact roles.

## 2026-12-18 Direction A - A-II-0 synthetic attribute feedback loop

A synthetic-only pairwise attribute-feedback implementation and Windows annotation UI were exercised in an isolated task worktree based on the then-current remote branch. The fixture comprised 16 procedural images and eight pair events (six development candidates, two held out). The frozen local DINOv2 ViT-L/14 Reg4 backbone was used only for inference on those generated images; it was not trained. Sixteen algebra/software checks passed, the actual Tk window and save/reload path were checked, and held-out scores reloaded in a fresh process without change. The two held-out synthetic directional comparisons were both incorrect (0/2), so the run provides software-path evidence only, not useful-visual-signal or transfer evidence.

Post-run review found malformed math markup in the frozen A-II-0 contract's point/region and Ridge formula blocks. The contract remains unchanged at SHA-256 `0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592`; the notation issue and tested implementation are recorded in `docs/research_preparation/p1a_ii_feedback/CONTRACT_NOTATION_ERRATUM.md`. Gate status is `DATA_AND_UI_CONTRACT=UNVERIFIED`, overall `INSUFFICIENT_VERIFICATION`. No real images, real labels, annotation queue, protected set or D-conf asset were accessed. No real pilot or next phase is authorized by this synthetic exercise. Complete details: `docs/research_preparation/p1a_ii_feedback/`.


## ABMG M1-W3 — B-cap vs Mask-fixed（2026-12-18）

- **M1-W1-R1：** 两个获准产品的实验已完成并封存，沿用既有记录；本轮未重跑。
- **M1-W2-R1：** R2 四臂匹配实验已完成并封存，Mask-fixed vs Count-fixed 的 AUROC 主比较已归档。其结果仅作为历史参照，不替代本轮比较。
- **M1-W3 执行：** 已在相同 R2 C0 normal memory 轨迹、原始候选顺序、Binary 反馈日历、C1 容量和评分机制下完成唯一一次 B-cap 匹配重放。B-cap 每次缺陷反馈仅截取完整距离准入集合 E 的前 8 个正向候选，并沿用先在完整 E 上计算的原始 β(E)；负向更新不截断。C0 normal memory 是各臂共用的正常参考及正常更新轨迹；C1 signed correction bank 是分支独立的有符号纠正锚点状态，两者分开报告。缓存、身份、候选、状态和逐组封存核验通过，7 项合成隔离/阈值测试通过；没有重编码、打开图像、读取 Type 或查询 Mask。
- **FPR-cap 离线端点：** 四臂均按产品独立选择封存全流上 FPR≤10% 的可达阈值。主差为 `FNR(B-cap)−FNR(B-mask-fixed)`：porcelain_doll +11.61 pp（95% 配对区块区间 [−0.75, +17.60] pp），sim_card_set +2.56 pp（[−0.62, +6.41] pp），等产品宏平均 +7.08 pp（[+0.58, +10.59] pp）。两产品点估计均有利于 Mask，但区间下界未超过预锁 1 pp 实用门槛，也没有落入等效界；判定为 **INSUFFICIENT EVIDENCE**。这些是封存测试标签参与阈值选择的离线 ROC 可达诊断，不能作为部署阈值或部署收益。
- **独立对象校准：** `NOT_EVALUABLE`。C64 每产品 64 个单视角属于不同对象，没有完整五视角正常对象组；不据此判为校准失败。取得合法独立完整五视角正常对象、冻结特征、可追溯身份以及每个校准时点的分支专属预测前状态后，才可能另行评估。
- **归档：** [M1-W3 报告](research_preparation/abmg_m1w3_archive/M1W3_BCAP_VS_MASK_REPORT.md)、[事前分析锁](research_preparation/abmg_m1w3_archive/M1W3_ANALYSIS_LOCK.md)、[缓存验收](research_preparation/abmg_m1w3_archive/CACHE_VALIDATION.md)、[Binary 隔离说明](research_preparation/abmg_m1w3_archive/BINARY_FEATURE_ISOLATION.md)、[校准状态](research_preparation/abmg_m1w3_archive/OBJECT_CALIBRATION_STATUS.md)及安全聚合 JSON。完整预测、逐项反馈、标签与状态仍为本地 local-only。本轮到此停止，没有启动下一项研究。
## ABMG M1-W4 Independent Five-View Object-Level Calibration（2026-12-20）

- **判定：** `OBJECT_CALIBRATION = NOT_EVALUABLE`。每产品当前获准的正常身份组为 68 个，由 4 个 Support 和 64 个 C64 旧校准对象组成，但没有完整且角色隔离的 C1–C5 正常对象组。没有计算新阈值、性能指标或测试 FPR。
- **资产边界：** Support 与 C64、测试身份交集均为零，跨角色图像摘要重复数为零。其他训练组的正常身份及权限为 `UNKNOWN / NOT_AUTHORIZED`，242 和 249 只是历史训练源规模，未据此扩展访问。
- **状态覆盖：** 初始点及反馈计数 16、32、48、64、80、96、112、113 的 C0/C1 摘要与对应状态收据核验一致，每产品共 9 个直接时间点。总需求为 porcelain_doll 114 点、sim_card_set 112 点。其余 105 和 103 个中间点未恢复。没有启动状态重放。
- **结果边界：** M1-W3 的 `INSUFFICIENT EVIDENCE` 及其封存分数保持不变。未创建校准锁、阈值轨迹或性能结果文件，未读取新图像、标签、Mask 或 Type，未重编码特征，也未改动 C0、C1、反馈或模型。
- **后续最低条件：** 需要明确批准的独立正常工件白名单、每件工件的完整五视角映射和正常状态、兼容冻结特征，以及对稀疏检查点之间进行确定性状态恢复并逐事件核验的授权。建议的每产品 80–100 组只作资源规划，不代表本轮已获准使用。
- **归档：** [M1-W4 索引](research_preparation/abmg_m1w4_archive/README.md)、[输入盘点](research_preparation/abmg_m1w4_archive/CALIBRATION_INPUT_INVENTORY.md)、[状态覆盖](research_preparation/abmg_m1w4_archive/CALIBRATION_STATE_COVERAGE.md)、[最终报告](research_preparation/abmg_m1w4_archive/M1W4_FINAL_REPORT.md)、[最低恢复要求](research_preparation/abmg_m1w4_archive/MINIMUM_CALIBRATION_RECOVERY_REQUIREMENTS.md)及安全聚合 JSON。

本轮到此停止，Direction A 及其他历史记录均保留。\n

## Direction A A-II-0-R1 — synthetic feedback acceptance repair (2026-12-20)

- The versioned synthetic-only contract is frozen at `b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a`; the historical R0 contract and R0 run remain unchanged.
- Pair-08 was visually reviewed before its stored score/weights were opened. The registered displayed comparison is contradicted by visible texture disruption. R0's registered 0/2 result is preserved; the post-review descriptive recount is 1/2 without retraining.
- The final R1 eventloop-v2 path uses one-answer-per-event process isolation, strict event/seal ordering and idempotent recovery. Six candidates produced four accepted updates and two skips; the state digest and both held-out scores exactly match the preserved R0 artifacts.
- Two fixed P/D synthetic controls produced positive frozen-readout response deltas (+0.03737, +0.02723). This is limited synthetic-control evidence, not real-image validity or transfer evidence.
- All R1 event/gateway, future-label permutation, repeat, antisymmetry, skip and three interruption-recovery checks passed. R0's recorded source hashes for all five Python modules differ from the current source tree, so exact byte-level reconstruction of the R0 source remains unavailable.
- No real images, real labels or protected assets were accessed. No real annotation was started. The R1 headless gateway is not yet wired into the annotation GUI; a separate GUI integration/Windows regression is required before any real pilot.
- Details: [R1 acceptance report](research_preparation/p1a_ii_feedback_r1/A_II_0_R1_ACCEPTANCE_REPORT.md), [event isolation](research_preparation/p1a_ii_feedback_r1/EVENT_ISOLATION_VALIDATION.md), and [controlled visual response](research_preparation/p1a_ii_feedback_r1/CONTROLLED_VISUAL_RESPONSE.md).

## Direction A A-II-1 - Windows GUI / R1 gateway integration (2026-12-20)

- **Status:** `READY_FOR_OWNER_REVIEW` / `ENGINEERING_PASS`, synthetic-only. A-II-1 wired the current two-image Windows Tk interface to the isolated R1 event gateway and fixed Pairwise Ridge path. This is software-path evidence, not real attribute validity or cross-product transfer evidence.
- **Windows acceptance:** the actual GUI rendered and accepted injected interactions; all eight gates passed. Six unique synthetic events and one blind repeat were exercised. Three legal comparisons (`q=+1,-1,0`) updated Ridge; three events were skipped under the registered rules. The blind repeat did not update state.
- **Point-to-Ridge evidence:** independent Point/region/pooling computation, GUI serialized relation vector, prediction seal, and Ridge D row agreed with maximum absolute and relative error 0.0. P1 retained the same R/C after a changed source Point; P2 changed both valid regions and its relation representation. Stale reuse, post-seal tampering, wrong seal, old revision, and out-of-order requests were rejected.
- **Persistence:** restart recovery passed after answer write, after gateway Reveal, and after model commit before gateway acknowledgement. One logical event was applied at most once. The frozen contract and safe aggregate are indexed at [A-II-1 archive](research_preparation/p1a_ii_1/README.md); detailed per-event traces and screenshots remain local-only.
- **Inputs and boundaries:** used only cached synthetic DINOv2 features and valid-patch masks. No backbone inference, feature extraction, real image, real annotation, Point, truth, or held-out item was accessed. Real pilot remains unstarted and needs a separate owner authorization with a bounded source queue.
- **Next action:** owner review of the engineering archive. Do not infer scientific success or begin A-II-2 from this acceptance result.

## ABMG M1-W4-R1 资格准入停止（2026-12-20）

- **唯一科学判定：** `OBJECT_CALIBRATION = NOT_EVALUABLE`。资格门在阶段 1 未通过，本轮停止。
- **资格核查：** porcelain_doll 有 242 个、sim_card_set 有 249 个完整正常 C1–C5 路径登记组。训练元数据没有独立 physical ID 字段，已验证物理工件身份数均为 0。排除已知 Support/C64 角色后有 174/181 个路径登记组，但额外参数选择/保护角色及跨角色图像内容重复投影均为 `UNKNOWN`；这些组不构成白名单。每产品最终合格正常工件数为 0，低于 n=9 最低可计算支持。
- **阶段边界：** B1/B2/C/D 均已授权但未到达。未检查候选特征、读取候选图像、生成特征、恢复 C0/C1 状态、生成阈值或预测、关联测试真值，也未计算性能指标。已有 M1-W4 归档的状态覆盖记录仅作继承，未复核：每产品 9 个直接点；114/112 个所需点中的 105/103 个中间点仍待核验。
- **历史结果：** M1-W3 的 `INSUFFICIENT EVIDENCE` 与封存结果未更改。本轮没有产生 B-cap 对 B-mask-fixed 的性能比较。
- **范围修正披露：** 初版资格脚本曾计算完整源 JSON 哈希并扫描训练段后的测试区段原始字节以跳过该区段；未解码或使用测试字段、标签或结果，初版输出已作废。最终 train-only 版本在获准训练投影处返回，未读取测试区段。
- **资源与隐私：** 最终资格脚本在 `torch` 环境运行，CPU 0.578125 秒、脚本墙钟 0.576186 秒、GPU 0 秒；峰值 RAM 未捕获。完整私有资格清单仍是本地 `local-only` 文件。未新增特征缓存。
- **归档：** [M1-W4-R1 索引](research_preparation/abmg_m1w4_r1_archive/README.md)、[资格停止报告](research_preparation/abmg_m1w4_r1_archive/M1W4_R1_QUALIFICATION_REPORT.md)、[最低恢复要求](research_preparation/abmg_m1w4_r1_archive/MINIMUM_RECOVERY_REQUIREMENTS.md)及安全聚合 JSON。Direction A 和其他研究记录保留。

本轮到此停止，不启动后续 ABMG 实验。

## ABMG M1-W4-R2 — 官方 sample key 资格修订与独立正常对象校准（2026-12-20）

- **结论：** `FPR_CONSTRAINT_NOT_MET`。Real-IAD 官方 sample key 与本地旧路径分组逐成员一一对应；最终合格独立正常五视角对象为 porcelain_doll 174、sim_card_set 181。物理序列号独立性仍未验证。
- **状态恢复/校准：** 已核对 226 条反馈事件、36 个直接历史检查点；完整覆盖 114/112 个阈值状态。仅对最终白名单内 1,775 个正常视角补齐特征。1,515 个对象级预测在关联测试真值前封存。
- **主结果：** `FNR(B-cap)-FNR(B-mask-fixed)` 等权宏平均 +6.69 pp，配对区块 95% 区间 [+4.81,+8.68] pp；但 4 个产品/分支操作点中 3 个实际 FPR 高于 10%（瓷娃娃两臂 11.62%；sim_card_set B-cap 12.85%）。不能声称在预定 FPR 约束下有可部署优势。固定排序与 M1-W3 封存分数一致；本结果不改写 M1-W3。
- **R1 保留：** M1-W4-R1 原 `NOT_EVALUABLE` 判定、报告、资格脚本和收据未改动；R2 是基于官方公开样本键的版本化资格协议修订。
- **数据边界：** 未打开 D-conf、旧 target folds、测试图像、未查询 Mask/Type 或混合源 JSON 的保护 test 字节。真实身份、白名单、特征、逐对象分数/预测和真值保留在本地忽略目录；Git 只归档安全聚合、冻结规则和本轮脚本。
- **归档：** [M1-W4-R2 索引](research_preparation/abmg_m1w4_r2_archive/README.md)、[资格报告](research_preparation/abmg_m1w4_r2_archive/M1W4_R2_QUALIFICATION_REPORT.md)、[最终报告](research_preparation/abmg_m1w4_r2_archive/M1W4_R2_FINAL_REPORT.md)、[安全总摘要](research_preparation/abmg_m1w4_r2_archive/SAFE_AGGREGATE_STATUS.json)。

本轮 M1-W4-R2 到此结束，不启动后续 ABMG 实验。Direction A 和此前研究记录继续保留。

## ABMG M1-W5-D0 — Fixed-trajectory diagnosis (2026-12-28)

- D0.1–D0.3 passed on 1,515 exposed development objects. W4-R2 remains `FPR_CONSTRAINT_NOT_MET`. Holding either effective threshold series fixed, M scores reduce FPR and raise FNR in both products. Threshold-only changes explain 74/84 FN repairs in the scalar comparison, while all 15 new FN are score-only.
- With the M thresholds fixed, independent patchwise returns toward C0 leave at least 25 porcelain and 17 SIM normal positives (24 allowed each). Porcelain is impossible within this family. SIM is not ruled out. Of 105 prior repairs, 69 are exposed.
- Eight of 15 new FN pass a necessary-condition screen for single-positive deletion. Actual dilution remains unknown. T is the first review question. No follow-up ran. See the [D0 archive](research_preparation/abmg_m1w5_d0_archive/README.md) and [report](research_preparation/abmg_m1w5_d0_archive/REPORT.md).

## ABMG M1-W5-T — 正常参考与同状态判别诊断（2026-12-28）

- 1,515 件全部 BOTH_MATCH。M 相对 B 的缺陷参考排名在瓷娃娃、SIM 分别升 4.00、0.30 pp。同状态实际缺陷与正常工件按对数量加权的胜率分别升 4.10、0.97 pp。两产品均有选择性判别收益证据，SIM 较弱。
- 限幅改变 3/3,030 个分支判定，均为误报变化。SIM 两次未刷新均未改变相关状态。W4-R2 保留 FPR_CONSTRAINT_NOT_MET。
- 共用 M 生效阈值时，相对 C0 有益抑制 53 件、有害 45 件。基础余量的组间方向跨产品相反。P 仅作未来可证伪问题，未启动后续研究。见[索引](research_preparation/abmg_m1w5_t_archive/README.md)、[报告](research_preparation/abmg_m1w5_t_archive/REPORT.md)和[表格](research_preparation/abmg_m1w5_t_archive/TABLES.md)。
