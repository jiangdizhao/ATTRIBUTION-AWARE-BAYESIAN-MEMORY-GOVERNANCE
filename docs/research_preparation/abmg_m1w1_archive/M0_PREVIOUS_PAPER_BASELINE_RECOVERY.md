> 安全归档副本：原始报告保留在本地且未修改。此副本移除了本机路径、受保护身份/逐事件哈希及私有运行产物路径；保留报告中的算法、协议、聚合结果、负结果和限制说明。

# LP-M0 — Previous-Paper Baseline Recovery

**Prepared:** 2026-12-01 (Australia/Sydney)
**State:** source/run provenance recovered with limits; independent reproduction **NOT_RUN**; M1 comparisons **PROTOCOL_ADAPTATION_REQUIRED**; execution **HOLD**.
**Controlling handoff:** [本机路径已移除]
**Scope:** read-only source, manifest, receipt, and aggregate review. No model load, inference, feature extraction, training, image/mask access, numerical replay, test run, or change to the previous-paper repository.

## 1. Decision and evidence boundary

The November 2026 implementation and the two Real-IAD execution source revisions are recoverable. The archived N-shadow supplement also has 102/102 Stage A completion receipts and a separate supplementary-run source identity. These facts establish executable source recovery and historical provenance; they do not make M0 an independent reproduction.

The previous paper’s reported result, the archived supplementary result, and the verified execution receipts are distinct evidence. The supplied 2026-12-01 handoff reports manuscript gains for Gaussian signed correction (AUROC +0.02542; BER −0.01194) and Signed kNN (+0.01239; BER −0.01359). Those are manuscript-reported values, not recalculated here. The 2026-11-17 archived supplement instead compares F-B with N-shadow+B3. Neither result is a strict four-image-total study: its normal information budget is four reference images plus 64 separate protected normal-calibration images per category.

The recovered source is sufficient to design a fair M1 replay. M1 changes the question and, for Type/Mask/attribute-addressed writing, the acquired feedback. It therefore needs an explicitly labelled protocol adaptation, field-by-field authorization and costing, and a separate M1 execution GO. The current work remains preparation under the v1.2 plan; it does not reallocate the approved A/ABMG/C strategy or grant data access.

## 2. Repository and revision recovery

| Repository / evidence | Verified identity | Finding |
|---|---|---|
| ABMG workspace | [本机路径已移除], branch `stage3-eg-famar-execution`, HEAD `bce756d1f04e37b9b269cde3e3715a6152fab68a` | Report destination. Existing unrelated deletions and untracked research artifacts were preserved. |
| Previous-paper repository | [本机路径已移除], branch `calibration-stagea-consolidated-20261114`, HEAD `45f9ba81437003b519d1f217ba3268a5d2f13201`; origin `https://github.com/jiangdizhao/Memory-Governed-Online-Few-Shot-Anomaly-Detection.git` | Matches the handoff-recorded branch and HEAD. The checkout is not clean: `experiments/calibration/final_benchmark/__init__.py` is modified and other pre-existing worktree changes/deletions are present. No checkout, cleanup, restore, or write was performed there. |
| Other registered worktrees | [本机路径已移除] at detached `[运行或身份哈希已移除]` (prunable; gitdir target missing); [本机路径已移除] at `[运行或身份哈希已移除]`, branch `calibration-b3-state-lag-a1-20261030` | Reported from `git worktree list --porcelain`; no worktree was pruned or modified. |
| Original Real-IAD run 1 | `realiad-final-20261111-r1-40d61c3`; source `40d61c3e948bdb89088f70845d2562444066d6e3` | Run plan and per-trajectory receipts bind this source; the supplementary completion receipts reference 36 trajectories from it. |
| Original Real-IAD continuation | `realiad-final-20261113-remaining54-a3688e87ac16`; source `a3688e87ac165866fa4c4ddb3501f96258500534` | Per-trajectory receipts verify the remaining 54 trajectories. The launch-time `remaining54_execution_manifest.json` is a pre-launch record (`PREPARED_NOT_LAUNCHED`), so it is not evidence that the later receipts were never executed. |
| Archived N-shadow supplement | archive commit `22919c588dad27e57290a16dea39322d59b96eff`; attempt output [本地封存产物路径已移除] | Archive commit is not treated as the run’s execution SHA. `RUN_STATE.json` records supplementary `source_git_head=55c8ef8f0d5807be58a5d085efdd6aeb9370ba50` and `runner_source_sha256=ef07d1f4bb2d68f037cc566b1dc8c9a835736a8c335624523da8978f1699e2ce`. |

The supplement’s 102 permitted `stage_a_completion_receipt.json` files report `SEALED_COMPLETE` for all trajectories: 36 reference the first Real-IAD source commit, 54 the continuation commit, and 12 VisA trajectories reference `ddbd59efe8897877b03c1b2a2ff19222fa5c5997`. Every receipt includes hashes for its original Stage A journal/seal and private feedback-transition receipt. The aggregate reports 90 Real-IAD and 12 VisA trajectories, 345,917 image events, 345,917 exact state digest/version matches, and 10,485 native query-event score checks at the recorded tolerance. This verifies the archived replay/parity report; it is not a new replay.

The attempt-level `RUNTIME_IDENTITY.json` contains a nested older engineering model receipt (`r1s4b-switch-s0-512-20261031-a1`, source `[摘要哈希已移除]`). That nested record is not the N-shadow campaign source identity and is not used as such. The supplementary campaign identity above comes from its `RUN_STATE` and runner hash; each trajectory’s `original_source_commit` identifies the source for the inherited run.

The 2026-11-17 branch HEAD is the primary source-recovery pin. At that commit, the scoped Real-IAD scorer and runner inherit the same behavior as the run commits; the later changes in `native_backend.py` and `runner.py` are VisA identity/atomic-unit support. Other direct correction dependencies listed below are unchanged in the scoped commit comparison. The `final_benchmark/__init__.py` worktree edit means a future launch must use a clean, explicitly pinned source tree or first resolve that local delta under separate authorization.

## 3. Manuscript, archive, provenance, and reproduction status

| Evidence layer | Recovered record | Correct interpretation |
|---|---|---|
| Historical manuscript result | The 2026-12-01 handoff reports 2026-11-27 manuscript gains: Gaussian defect-side feedback AUROC +0.02542 / BER −0.01194; Signed kNN +0.01239 / BER −0.01359. | Reported by the handoff as cross-checked against the manuscript; not recalculated in M0. The manuscript PDFs were not part of this local source/receipt review. |
| Archived experiment result | The 2026-11-17 frozen handoff and local aggregate report N-shadow+B3 minus F-B Real-IAD BER = +0.011941, category-paired 95% CI `[+0.007753,+0.016364]`, with F-B lower BER in 27/30 categories. VisA difference is +0.007087, CI `[-0.004571,+0.019605]`. | Completed supplementary evidence, not the manuscript’s primary comparison and not evidence that Gaussian necessarily beats Signed kNN. No supplementary trajectory was rerun. |
| Verified run provenance | Source commits, run IDs, dataset release/identity-manifest digests, checkpoint/model-receipt digests, role/stream manifest digests, and per-trajectory seal/feedback-receipt hashes are present in the inspected plans and receipts. | Historical source and artifact provenance recovered at the recorded hash level. The actual image identity lists and private feedback payloads were not opened. The exact original shell invocation and full runtime environment lock were not recovered. The available `docs/calibration/final_benchmark_launch/EXECUTION_COMMANDS.md` contains prospective launch instructions explicitly marked as not run, so it does not fill that gap. |
| Executable implementation recovery | November source at `45f9…`, with run-specific source pins `40d61c3…` and `a3688e…`; supplementary runner source identity `55c8…` plus SHA-256 above. | Enough to specify the reuse seam. Source availability is not authorization to execute it. |
| Independent reproduction | None performed. | **NOT_RUN**, as required by LP-M0. |

## 4. Recovered November baseline and protocol proposal

### Encoder and initial normal information

- Encoder: DINOv2 ViT-L/14 Reg4, checkpoint file `dinov2_vitl14_reg4_pretrain.pth`; the bound plan records checkpoint SHA-256 `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51` and principal model-receipt SHA-256 `af2423c89d28d865550127a27173d3c37ddd7b3cd003f26da52d560fd92868e2`.
- The frozen native path resizes to 448, center-crops 392, concatenates zero-based blocks 5/11/17/23 into one 4096-D descriptor per patch, and validates a `(784, 4096)` FP32 tensor (28×28 patches). The four-Support fixed bank is 8,192 × 4,096 FP16 prototypes (64 MiB), built using the inherited four-view augmentation recipe. Its source profile includes fixed-bank capacity 25,000, 5,000 per image, four augmentations, concatenated features, C0 Top-32 candidate patches, and max image aggregation.
- The budget is 4 Support normals plus 64 distinct protected normal C64 calibration images per category: **68 initial normal images, not strict four-shot total**. C64 is used for calibration/commissioning and is not appended to the principal Fixed Bank, Greedy memory, or correction memory. Do not substitute the 36,465-image source-normal cache.
- The plans bind the Real-IAD local release (`[摘要哈希已移除]`), identity-manifest digest (`[摘要哈希已移除]`), and category-specific role/stream manifest hashes. Conditions are P0 `(support=0, stream=0)`, P1 `(0,11)`, P2 `(1,0)`. These are hash-bound historical identities, not permission to open image bytes. The Gate 0 metadata-only role-selection algorithm is a later approved design and is explicitly not proof of how every historical Support identity was selected; retain that distinction.

### Scoring, normal writer, correction, and threshold state

- Preserve `NativeFourArmBackend`’s normal scorer and C0 path. C0 uses the native score map; its Top-32 patch IDs are the shared candidate set for correction and writing. Gaussian C1 update code applies its registered informative-patch filtering/weighting to these candidates.
- Preserve the Greedy normal writer: `MemoryArm("greedy_coreset", ...)`, K=1024 per native layer, flat/STM 1024, no LTM/buffer, two minimum events, promote every 16, 2 GiB byte ceiling, seed 0. Only a queried, verified normal can pass the informative-normal write gate. The writer consumes C0 evidence and the fixed initial normal reference; a verified defect must leave Greedy normal state unchanged.
- Gaussian Full C1 is the November native signed correction path (`r6`/`r9` wrapper over `SignedCorrectionCodebook`), with K=1024 total correction capacity. Its frozen inherited recipe includes `corr_weight=1`, `beta_scale=.5`, beta bounds `[.02,.20]`, outcome weights FP/FN/TN/TP `1.30/1.20/.60/.80`, patch-beta bounds `[.75,1.25]`, radius `.10` bounded `[.05,.25]`, kappa `1` with `.10` increments to `5`, merge epsilon `.05`, and registered FP/FN dN store floors `.10/.12`. Updates use verified sign (`+1` defect, `−1` normal), source-group exclusion, and the registered outcome/patch weighting. K=1024 is applied by the November capacity wrapper; do not substitute the older K=256 Stage-0 profile or run the historical v22 CLI/protocol.
- Signed kNN is `SignedKNNFIFO`: 4096-D FP32 anchors, capacity 1024, k=5 cosine-nearest voting, amplitude .02, signed FIFO replacement. Scoring excludes current/future positions and anchors from the same source group. It uses the same Top-32 patch features and feedback tape.
- Initial detector threshold is the higher empirical q90 on 64 C64 normal scores; initial writer scale is `max(sample SD(C64), .02)`. B3 rescoring uses the same C64 identities under the arm’s current detector state, q=.90/higher, at least 16 valid normals, and at most .01 threshold movement per state transition. Writer/C1 outcome attribution retains the initial C64 reference threshold/scale. Keep these threshold roles distinct.
- Historical query policies also form part of the protocol: BEA arms start at price .8, use a 256-action history, .02 price steps and `[.05,3.0]` bounds; Margin-rho uses `L=min(64,max(16,floor(.2*T_c)))` as its event horizon, keeps the entire boundary group cold, and uses identity-hashed cold-start/ties and past-only 1−rho quantiles over at most 256 utilities. Query-price/margin state is not the anomaly threshold.

### Group order, feedback tape, and evaluation boundary

- Real-IAD is processed as five-view source groups, camera order 1–5. Each group is scored from a common pre-group snapshot; per-arm query proposals use pre-group policy state; at most one query per arm/group executes; and the per-category cap is `floor(.03*T_c)`. No forced queries or end-of-stream top-ups. The stored group/stream manifests fix the event order and seeds.
- Prediction rows and group seals are fsynced before the query broker discloses the purchased image’s official binary label. Updates happen only after that seal and affect later groups. An F-B query can be inherited by N-shadow as registered; other arms do not receive its label. Unqueried outcomes stay on the evaluator side until all relevant Stage A seals.
- The historical tape is hash-bound through original Stage A journal/seal and private feedback-receipt references. It is not exported here as a new plaintext label file. M1 tape extraction must preserve this ordering and only expose already-purchased labels under a separate M1 authorization.
- Stage B evaluation follows sealed Stage A through `evaluate_sealed_category` and a label-projection authorization. Primary image-level endpoints are AUROC/AP, BER, FPR/FNR. Known/unknown defect behavior, masks, or pixel endpoints are included only when their labels/roles are separately legal. Count future units by independent source group/object, not by repeated view. No protected calibration, D-conf, Mint/PCB, or other sealed evaluation data was accessed in M0.

## 5. Recoverable and missing artifacts

| Artifact | State |
|---|---|
| Branch/HEAD/remote/worktrees; original run source commits; source-bound plans; dataset/checkpoint/identity hashes; run/category seals; 102 supplementary completion receipts; archived aggregate results; November source APIs | Recovered read-only. The supplement reports all 102 original journal/seal and private-feedback receipt hashes. |
| Exact per-category Support/C64 member IDs and raw role manifests | Their hashes are available in run receipts. Member lists were not opened; use the approved identity/hash receipts after authorization. Historical selection should not be inferred from the later Gate 0 ranking rule. |
| Historical queried event/feedback tape as a directly reusable exported artifact | Receipt chain and source journals are hash-bound, but the journal/private-feedback payloads were not opened or transformed. M1 must receive an authorized read-only tape export with schema, label authority, and digest. |
| 2026-11-27 manuscript PDFs | Not inspected in this M0 source/receipt review; manuscript metrics above are handoff-reported. |
| `P0_Joint_Research_Readiness_Audit_2026-12-01.md` referenced by the 12/1 handoff (reported SHA-256 `[摘要哈希已移除]`) | Not found in the ABMG workspace or Downloads by its cited name. The handoff summary was used; do not treat the absent audit file as independently reviewed. |
| Exact original shell invocation and full environment lock; clean previous-paper worktree | Not recovered. The available launch-command document describes commands marked not run, not the original invocations. The previous-paper worktree is pre-dirty and remains unchanged. |
| Rich Type/Mask/attribute-region feedback rights and costs for new M1 acquisition | Not authorized/recovered as an M1 dataset. Existing binary feedback must not be relabelled as Type, Mask, or attribute-region supervision. |

## 6. Minimal adapter design and M1-W contract

**Reuse seam.** Keep the November `NativeInputEncoder`, fixed Support bank, C0 scorer, Greedy normal writer, group runner, broker, B3/calibration, and evaluation boundary. Add a narrow correction interface that supports `snapshot/digest`, `score(Top32, snapshot, source_group, position)`, and `update(Top32, verified fields, source_group, position)`. Change only the correction component for M1-W. Keep its updates downstream of the existing sealed query/feedback order. Do not copy/rebuild the inherited modules in M0.

**M1-W hypothesis.** On the same normal trajectory, fixed Top-32 candidates, initial correction state, capacity, kernel and historical F-B feedback tape, evidence-authorized region/type writing will improve future anomaly errors on the authorized scope and reduce off-scope harm compared with ordinary signed updates. Addressing itself is not a contribution unless it beats the same-information non-addressed control and simple prototypes.

| Comparison | Contract |
|---|---|
| Original Gaussian signed C1 | Preserve the exact K=1024 writer/readout configuration above. |
| Signed kNN | Preserve K=1024, k=5, amplitude .02, FIFO and exclusion rules. |
| Same-information non-addressed signed correction | Receive the same acquired fields, label events, candidate patches and total capacity, but collapse address-specific writes into one shared correction store. |
| Simple region/type prototypes | Use directly supervised region/type when purchased; cap bytes/evidence equal to other arms. Region or anomaly Mask alone does not create an attribute-region binding. |
| DPB-DF-style defect filter and patch bank | Separate **adaptation**, not source-faithful reproduction: filter the common Top-32 using local density against the fixed normal reference, then store eligible defect evidence in a bounded defect bank. Original DPB-DF targets few-shot, multi-class defect classification with a local-density filter, per-class Dynamic Patch Bank and Elastic Weighted Feedback; its encoder, data, label protocol and classifier differ. Binary-only feedback cannot create a class-specific bank; Type must be explicitly acquired and costed. Restricting to the shared Top-32 and inherited normal trajectory is an M1 fairness adaptation. See the [paper](https://doi.org/10.1016/j.engappai.2026.116388) and [author code](https://github.com/YoungerAnonymous/DPB-DF). |
| Quality-matched broadcast/shuffled-address and no-write controls | Same count/quality of updates; wrong or broadcast scope is diagnostic, not a deployable comparator. Oracle address is diagnostic only and never counted as legal system success. |
| Future evidence-addressed writer | Candidate, not implemented: write only to an explicitly authorized attribute/type/region/context address; retain unknown/new/abstain; cap each event’s total evidence weight so correlated patches are not treated as independent labels. |

**Feedback authority is stratified, not bundled.** Binary-only uses the paid image-level 0/1 label and cannot infer a defect location. Type uses a separately acquired verified type field and its incremental cost. Mask uses a separately acquired anomaly region mask; a mask alone does not bind that region to a named attribute, so an attribute-specific claim requires that binding as another authorized field. Give all methods in a comparison the same available fields and charge annotation/acquisition cost. Unknown is not absent. The historical tape provides binary feedback only; M1 cannot claim rich-feedback gains from it.

**Fixed-threshold mechanism isolation.** First replay every writer under the same frozen historical threshold schedule and fixed query/feedback tape; this isolates the score/update mechanism and exposes scale mismatch. Score ranking metrics and fixed-threshold BER/FPR/FNR are reported together. **Matched state-consistent calibration** is a separate subsequent comparison: identical C64 identities, each candidate rescored in its own registered state, same q90/higher/minimum-count/movement policy. Do not silently mix a new threshold with the mechanism-only contrast.

## 7. M1-R contract and conflict-activation diagnostic

**M1-R hypothesis.** With memory snapshots and evidence histories fixed, scoped or independent positive-evidence readout will preserve supported defect evidence under local positive/negative conflict while controlling the FPR cost. This depends on observed activation; do not assume conflicts are frequent.

Compare on identical snapshots, candidate patches, source exclusions and feedback histories: (1) ordinary signed net readout; (2) positive-only; (3) a simple conflict gate that attenuates only where both signs are active; (4) type/region/context-scoped readout; and (5) the independent-positive-evidence lower-bound candidate. The latter can be specified as `max(s_signed, max_k F_k)` with `F_k` restricted to independently supported eligible positive evidence; its algebraic score floor does not guarantee correctness and may raise FPR. Do not change storage while comparing these readouts.

Existing code exposes sign occupancy/write receipts and net corrected scores, but the native score path discards the per-sign `_score_arm` diagnostics and returns a `ScorePacket` without separate positive/negative activation. Sign counts alone cannot establish that both signs were active on the same patch. The available receipts therefore do **not** establish conflict frequency.

**One bounded future diagnostic:** after M1-R GO, replay only the existing Real-IAD P0 condition (Support seed 0 / stream seed 0), all 30 categories, using original F-B state/feedback receipts and no new query decisions. For each Top-32 patch, record separately the eligible positive and negative kernel activation after same-source/future exclusion; predefine numerical activation floors; report simultaneous activation per patch/image/group/category and relate it to repair/harm only after seals. No new labels or masks. The replay requires authorized access to the exact run’s image/features and DINOv2 checkpoint if stored receipts lack patch vectors; that access must be granted before any model load or inference. Zero/rare activation yields INCONCLUSIVE or stop-investment, not a post-hoc claim that the conflict method failed or succeeds.

For both M1-W and M1-R report AUROC/AP, BER, FPR/FNR, legally supported known/unknown defect behavior, activation rate, repairs and harms, cross-scope damage, annotation/query cost, memory bytes and runtime. Use category/source-group paired summaries and show category results, not only macro means. If only extra Type/Mask information explains gains, report the supervision value and withdraw the update-mechanism claim.

## 8. Proposed commands, resources, authorization, and stop

No M1 entry point exists yet, so the following is a **future command interface proposal, not a runnable command or authorization**:

```powershell
# After an M1 contract is frozen, source is clean/pinned, and data access is approved:
conda run -n torch python -m experiments.calibration.abmg_m1_replay `
  --contract docs/research_preparation/M1_W_CONTRACT.md `
  --source-run realiad-final-20261111-r1-40d61c3 `
  --continuation realiad-final-20261113-remaining54-a3688e87ac16 `
  --condition P0 --phase preflight

conda run -n torch python -m experiments.calibration.abmg_m1_replay `
  --contract docs/research_preparation/M1_R_CONTRACT.md `
  --source-run realiad-final-20261111-r1-40d61c3 `
  --continuation realiad-final-20261113-remaining54-a3688e87ac16 `
  --condition P0 --phase score-seal
```

These commands require an authorized implementation first. This baseline is DINOv2 and belongs in the default `torch` Conda environment; do not load DINOv2 through `dinov3`. Any separately approved DINOv3 method must run only under `dinov3` and be reported as a distinct encoder/protocol arm.

Historical resource envelope: the completed 102-trajectory supplement reports 10,087 s Stage A, 10,828 s through Stage B, peak sampled RSS 7.16 GB, PyTorch GPU allocated/reserved high-water marks 1.57/14.28 GB, and a 274 MB output tree. These are historical measurements, not a new M1 estimate. Overall GPU (600 h) and annotation (40 h) balances are UNKNOWN. v1.1/v1.2 budgeting caps M0 desk recovery at two workdays and any first approved candidate at five workdays, 30 GPU hours, and three configurations, charged to existing totals.

Before M1 execution, require a signed M1-W/R contract, a clean/pinned source tree, exact authorized Support/C64 and stream/tape hashes, a permitted read-only export of already-paid binary receipts, separately authorized Type/Mask/attribute-region acquisition and cost if used, a DINOv2 checkpoint permission, an explicit no-unqueried-label/no-mask boundary unless separately granted, a Stage A/Stage B seal plan, and a resource ledger. The missing P0 joint audit should be attached or its authoritative summary confirmed. Do not access D-conf, Mint/PCB, other protected folds, or the 36,465-image cache to fill provenance gaps.

## 9. Exact M0 disposition

- **Source and original-run provenance:** RECOVERED at source/manifest/receipt-hash level; run-specific source commits distinguished from archive commit and supplementary runner identity.
- **Historical manuscript result:** HANDOFF-REPORTED; not independently recomputed in M0.
- **Archived supplement:** 102/102 completed receipts and aggregate evidence recovered; NOT rerun.
- **Executable implementation:** November source reuse seam recovered at `45f9ba81437003b519d1f217ba3268a5d2f13201`, with original execution commits retained as above.
- **Independent reproduction:** **NOT_RUN**.
- **M1-W/M1-R:** **PROTOCOL_ADAPTATION_REQUIRED** for the fixed-tape, rich-feedback anomaly-detection comparisons; no strict-four-shot or strict-manuscript-reproduction claim.
- **Execution:** **HOLD** pending the authorizations and dependencies in §8. M0 delivers a recovery package only; it does not implement M1-W, M1-R, or M2.
