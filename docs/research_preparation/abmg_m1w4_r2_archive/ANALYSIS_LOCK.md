# ABMG M1-W4-R2 Analysis Lock — identity protocol revision

Status: **FROZEN BEFORE APPLYING THE OFFICIAL SAMPLE-KEY RULE TO THE TRAIN PROJECTION AND BEFORE OPENING ANY NEW CALIBRATION SCORE OR EVALUATION RESULT.** This lock revises only M1-W4-R1 sample identity qualification. It does not alter or replace R1's archived `NOT_EVALUABLE` result, report, script, or receipts.

## Revision basis

The official CVPR 2024 paper describes Real-IAD as a multi-view dataset and defines sample-level evaluation by integrating view results. Tencent's official Real-IAD repository and the official dataset card publish the same `--sample_key_pat`, and state it applies across experiment settings:

`([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_`

Sources checked 2026-12-20:

- CVPR Open Access paper: https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_CVPR_2024_paper.pdf
- Tencent official repository, evaluation instructions: https://github.com/Tencent/AnomalyDetection_Real-IAD
- Official Real-IAD dataset card: https://huggingface.co/datasets/Real-IAD/Real-IAD

For this public-dataset development study, a validated official sample key plus complete C1–C5 mapping is accepted as `DATASET_SAMPLE_IDENTITY_VERIFIED`. This does not establish `INDEPENDENT_PHYSICAL_SERIAL_IDENTITY_VERIFIED`; production serial uniqueness remains `INFERRED / NOT_INDEPENDENTLY_VERIFIED` and will not be claimed.

## Frozen qualification procedure

1. Reuse only the R1 final local-only train projection. Do not reopen or hash the mixed train/test JSON. Product names remain separate identity namespaces.
2. Apply the official regex to each train image basename. Require exactly one unambiguous key and one camera token in C1–C5. Retain parse failures in the denominator and report parse rate.
3. Build official sample groups from all projected train rows. A candidate requires exactly five distinct paths, exactly cameras C1–C5, and five verified normal statuses.
4. Independently rebuild the M1-W4-R1 legacy path groups using its frozen `_C[1-5]` path replacement rule. Compare every member tuple `(relative_path, camera_id)`. Official and legacy groupings must map one-to-one with identical member sets. Group-count equality alone is insufficient. Any split, merge, missing view, duplicate camera, repeated path, alias, or identity conflict excludes affected groups.
5. Verify R2 role provenance by matching the `role_sha256` pinned in `frozen_inputs.local-only.json` to the role manifests and verifying the frozen-input manifest against the R2 run receipt. For every R2 test group, require one R2 group ID, one official key, one R1 legacy path group, exactly five member tuples, and identical member sets under all three groupings. Parse identity fields only. Do not inspect R2 evaluation files or test truth.
6. For each candidate, assign role states `VERIFIED_CLEAR`, `VERIFIED_OVERLAP`, `NOT_APPLICABLE_WITH_EVIDENCE`, or `UNKNOWN_REQUIRED_PROJECTION_MISSING`. Support, C64/legacy calibration, and the R2 test stream are required role projections. The scoped R2 contract and its pinned manifest define prior selection as the recorded C64 calibration and prior exposed test stream. The exact pinned manifest schema lists only Support, C64, and `stream_group_order`; absent any contradictory scoped record, additional roles are `NOT_APPLICABLE_WITH_EVIDENCE`. Unexpected manifest roles or a failed identity projection produce `UNKNOWN` and exclude affected candidates. D-conf and old target folds remain closed and are not read.
7. Exclude known duplicate/alias flags, repeated training paths, explicit identity conflicts, any matching protected role sample key, and any existing authorized hash collision. If no authorized per-image hash exists, do not open a protected image to create one. Record unresolved cross-role pixel-level duplication as a limitation; dataset sample-key separation and known duplicate records remain the base evidence. If a specific duplicate or mapping conflict is found, exclude the affected sample.
8. Retain every candidate passing all requirements; no score-based selection and no 80–100 cap. Require at least n=9 per product for the finite-sample threshold formula to be computable. n=9 is not a precision guarantee.
9. Freeze the private white-list digest, role receipt digests, safe aggregate and this lock supplement before accessing any calibration score. A qualification failure for either product stops all downstream B1/B2/C/D work and yields `NOT_EVALUABLE`.

## Analysis contract if both products qualify

No change from the M1-W4-R1 design other than the identity rule above:

- Arms: B-cap and B-mask-fixed only. Shared C0 normal-memory trajectory; separate C1 signed-correction banks; capacity 1,024; B-cap positive K=8 after the original distance gate, full-E `β(E)` and no renormalization. Original negative updates, scoring, merge/replacement/skip rules, feedback sequence and BEA trigger calendar remain fixed.
- Calibration data never writes to C0 or C1. Use the same normal samples for both arms and the actual state at each trigger time. Restore and verify all 114/112 product trigger states and event summaries; never substitute the final snapshot for missing intermediate states.
- Object score: `max(S_C1, …, S_C5)`. `α=0.10`; `k=ceil((n+1)(1−α))`; raw threshold is `nextafter(S_(k), +∞)` in the scoring dtype. No initial clamp. Later refreshes use the original calendar and ±0.01 step limit. Updated thresholds apply only to later legal objects.
- Seal the full thresholds and per-object predictions before the independent authorized evaluator reads R2 object-level truth. Test truth cannot choose or modify thresholds.
- Primary difference: `ΔFNR = FNR(B-cap) − FNR(B-mask-fixed)`, equal-weight mean over products. Report actual object FPR/FNR, confusion counts, repairs/harm and ranking integrity references.
- Paired circular moving-block bootstrap: block length 25, 2,000 valid replicates, seed 20261218, same within-product paired indices, then equal product weighting. No test-label threshold selection inside bootstrap. Practical FNR margin remains 1 percentage point. Use the original M1-W4-R1 decision classes without adjustment.

This is a development-stream result, not an unexposed external confirmation. Physical serial uniqueness and any unmeasured near-duplicate risk remain outside the claim.

## Implementation freeze and synthetic checks

- Qualification implementation: `scripts/research_abmg/m1w4_r2/qualify_official_sample_keys.py`
- SHA-256: `649B8A0974C4C06FD66CADDAA6625CAED4B59ECE79D9927EB1168AC667C78638`
- Synthetic tests: `scripts/research_abmg/m1w4_r2/test_qualification_synthetic.py`
- SHA-256: `44E9BFDD67C3C9FA1F0B1A2D2E7BAC582D7404E539B9B922A6448126A72DD6CA`
- Ten standard-library synthetic cases passed before applying qualification to actual local projections. They covered valid five-view passage; missing/repeated camera rejection; mixed keys; Support/C64/test role overlap; known duplicate and alias conflicts; unknown required roles; and input-driven n=9 support.
- Environment: `D:\anaconda3\envs\torch`, Python 3.11.14. No external code or package was downloaded or installed.

The qualification results below were sealed before B1 feature inspection and before opening any new calibration score, threshold, prediction, or evaluation outcome.

## Frozen qualification addendum — pre-score (2026-12-20)

This addendum records the output of the frozen identity procedure. It was written before B1 feature inspection and before accessing any new calibration score, threshold, prediction, or evaluation result. The private final whitelist and its digest remain local-only; the table and safe JSON contain aggregates only.

| Product | Train images | Official-key parse rate | Official keys | Legacy groups | Exact member-set mappings | Mapping conflicts | Support overlap | C64/legacy overlap | R2 test overlap | Final eligible normal samples | n≥9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| porcelain_doll | 1,210 | 100% | 242 | 242 | 242 | 0 | 4 | 64 | 0 | 174 | Yes |
| sim_card_set | 1,245 | 100% | 249 | 249 | 249 | 0 | 4 | 64 | 0 | 181 | Yes |

All official-key groups had five normal C1–C5 views. The official sample-key group sets and the M1-W4-R1 legacy path-group sets were in one-to-one correspondence with identical per-member `(relative_path, camera_id)` sets. The R2-pinned test streams had 758/757 groups and 3,790/3,785 views; their `group_id`, official sample key and R1 path-group identity also mapped one-to-one with identical member sets. No R2 test sample key overlapped the candidate train groups.

The R2 frozen-input digest matched its run receipt. All five authorized role manifests per product matched the R2-pinned role digest. Support and C64/legacy calibration were verified and excluded. Historical parameter-selection overlap was exactly the recorded C64/test union; its candidate overlap was 64 per product. No additional role field appeared in the pinned schema or scoped contract, so the additional-role state is `NOT_APPLICABLE_WITH_EVIDENCE`. Required role projections had no `UNKNOWN` groups. Known path aliases and duplicate flags were zero.

The qualification passes the finite-sample minimum. For the frozen eligible counts, the threshold ranks are `k=158` at n=174 and `k=164` at n=181 under `ceil((n+1)×0.90)`. All qualifying samples are retained. This verifies Real-IAD dataset sample identity, not physical serial uniqueness.

No legal per-image hash receipt was present in the scoped role/qualification records. Cross-role pixel-level or near-duplicate risk remains an explicit limitation. No specific duplicate conflict was found. Protected images were not opened. R1 whitelist rows outside this final eligible set remain private; no paths or sample keys are included in this addendum.

## B1/B2 execution lock — before feature scores

The authorized R2 cache inventory contains Support augmentation inputs, 64 single-view C64 rows, and the R2 test feature stream; it contains no compatible five-view feature cache for the newly eligible training groups. The existing R2 cache-validation receipt is `PASS` (20 feature files; 18 checkpoint snapshots) and binds to the sealed R2 global receipt. All 1,775 white-listed image paths passed file-existence checks. The feature output volume had 250.88 GiB free at preflight; the source image volume had 249.23 GiB free. The device is the registered RTX 3090 Ti.

Before opening any new calibration score, `prepare_calibration_features.py` is frozen at SHA-256 `9181B372190165A73562EAFE0A812528F23361AF6C168523DE41CE2878A53941`. It will hash only white-listed training images, compare those hashes with authorized existing Support/C64/test hash receipts, reject any within-white-list exact image duplication or role hash conflict, and freeze the resulting final private whitelist before loading the model. It will not open protected images, source JSON, test truth, or any prediction/score output. Feature extraction, if reached, uses only `native_runtime.encode_path` after verifying the pinned DINOv2 checkpoint/source and runs in the `torch` environment. The output tensors and per-view identities stay local-only.

No new calibration scores, thresholds, predictions, or evaluation labels had been accessed when this supplement was written. A post-hash freeze receipt and updated safe aggregate must be created before any scoring begins.

### Pre-score qualification and execution-path addendum

The exact-hash audit completed on the 1,775 white-listed images and compared them with the previously authorized R2 hash receipts for Support, C64, and the test stream. It found zero within/across-white-list duplicate groups and zero exact matches to those existing role hashes. No protected image bytes were opened or rehashed. The final eligible counts therefore remain 174 porcelain_doll and 181 sim_card_set; the frozen ranks are k=158 and k=164. The final private white-list is sealed by the local-only freeze receipt. No score, threshold, prediction, or test truth was opened.

The first feature-run attempt stopped before model loading because the worktree copy did not contain the default vendored source directory. No feature or score was produced. The exact R2-pinned local source snapshot was located at commit `45f9ba81437003b519d1f217ba3268a5d2f13201` and all six registered source hashes passed verification; nothing was downloaded or installed. The runner now takes that already verified source root explicitly and resumes only if the prior frozen whitelist is byte-semantically identical. This execution-only repair does not alter the identity or analysis rules. The superseding runner SHA-256 is `CDA557BB8CD589272373A687E1053332B276CFE79CDC09705BD84E3356A30E69`; the earlier attempted runner hash remains recorded above for audit history.


## M1-W4-R2 execution lock ? final pre-score contract (2026-12-20)

This supplement was frozen after official-key qualification, exact-hash exclusion, whitelist freeze, and white-list-only feature preparation, but before any newly computed calibration score, threshold, prediction, or post-seal evaluation truth was accessed. It applies only to the authorized M1-W4-R2 task and leaves the M1-W4-R1 `NOT_EVALUABLE` archive untouched.

### Frozen executable inputs

| Script | SHA-256 |
| --- | --- |
| `scripts/research_abmg/m1w4_r2/qualify_official_sample_keys.py` | `649b8a0974c4c06fd66caddaa6625caed4b59ece79d9927eb1168ac667c78638` |
| `scripts/research_abmg/m1w4_r2/prepare_calibration_features.py` | `cda557bb8cd589272373a687e1053332b276cfe79cdc09705bd84e3356a30e69` |
| `scripts/research_abmg/m1w4_r2/restore_and_calibrate.py` | `7e6ff7d1365d63d72da092f866870131be01f80b08a0b4b996e38f008e23e4f4` |
| `scripts/research_abmg/m1w4_r2/evaluate_sealed_predictions.py` | `019257f4cc0540619540da72d41a89f2e47e84dbe65991ed0a9caed38eac8c15` |

The code hashes above are the versions to be used for state audit, calibration, and post-seal evaluation. Any code change before scoring requires updating this pre-score supplement and rerunning state audit under the resulting lock hash; after the first calibration score is produced, the lock and scripts are immutable.

The calibration implementation will load the same complete white-list for both arms. For each state it computes the native R2 `score_c0` map and Top-32 features, applies each existing C1 delta only to its original Top-32 locations, and takes the maximum over the full 784-patch C0 map for each view. The object score is the maximum of its C1?C5 view scores. The feature manifest identity, per-product shape/dtype/bytes/SHA, frozen whitelist digest, and pre-score freeze receipt must all match before scoring. Scoring is read-only and must leave C0, B-cap C1 and B-mask-fixed C1 digests unchanged.

For each original trigger state, calibration scores are sorted in FP32; `k=ceil((n+1)*0.90)`, ties remain intact, and raw threshold is FP32 `nextafter(S_k,+inf)`. The initial threshold is unclipped. Each later threshold uses only the registered trigger calendar and is clipped to the prior threshold ?0.01. A refresh starts at the next object index after the feedback object that caused it. No calibration object enters C0/C1 and no threshold update changes the feedback or memory trajectory.

After all calibration scores and the complete threshold trajectory are durably sealed, the existing R2 and M1-W3 sealed view-score files may be read. Their file hashes must match their respective global seals; their object maxima, C1?C5 identity, and per-object state signatures must match the sealed prediction rows. Hard predictions are created with `score >= threshold`, then the full object prediction stream is sealed. Only after that seal verifies may the independent evaluator selectively associate the R2 `group_ids`, `group_indices`, and object-level Binary `labels`; it will not decode historical per-group arm scores, images, Mask, Type, D-conf, old folds or source JSON.

The evaluator reports each product and arm's actual object-level TP/TN/FP/FN, FPR, FNR, BER, AUROC and AP, plus paired FP/FN repairs and harms, total error repairs/harms, net correct-object change, and threshold/limit summaries. Ranking metrics use the existing sealed scores and do not select thresholds. Main delta is the equal-product mean of `FNR(B-cap)-FNR(B-mask-fixed)`; positive favors B-mask-fixed. It uses the frozen 25-object circular moving-block bootstrap, 2,000 valid paired repetitions, seed 20261218; each product is sampled independently, the same indices are applied to both arms, thresholds and predictions remain fixed, and products are equally weighted. A replicate is valid only when both classes remain represented in each product. Ten contiguous chronological blocks and leave-one-block-out fixed-prediction deltas are the time-direction diagnostic. The original FPR ceiling (0.10), practical FNR margin (0.01), and decision classes remain as stated above; no threshold search or result-driven rule change is permitted.

### Actual pre-score preparation and resource receipt

- Both products passed official dataset sample-key identity and exact C1?C5 mapping; physical serial identity remains `INFERRED / NOT_INDEPENDENTLY_VERIFIED`.
- Final independent normal white-list sizes are 174 porcelain_doll and 181 sim_card_set. Frozen finite-sample ranks are k=158 and k=164. Every eligible object is retained; no score-based sampling occurred.
- All 1,775 allowed normal views lacked a compatible existing R2 feature cache and were encoded under the original pinned DINOv2 ViT-L/14 Reg4 source commit `45f9ba81437003b519d1f217ba3268a5d2f13201` and frozen checkpoint/source hashes above. Input 448, center crop 392, layers 5/11/17/23, grid 28?28, 4,096 channels. Inference model precision was `torch.float16`; saved features are FP32.
- Feature extraction elapsed 118.680 seconds; GPU peak allocated memory 694,736,384 bytes; process RSS was 1,359,482,880 bytes before and 2,777,583,616 bytes after encoding. Saved calibration feature arrays total 22,799,954,656 bytes (about 21.24 GiB). The extraction receipt did not capture process CPU time; this is not reconstructed.
- Runtime: `D:\anaconda3\envs\torch`, Python 3.11.14, torch 2.0.1+cu117, CUDA 11.7, 2 torch threads; CPU identifier Intel64 Family 6 Model 191, 16 logical CPUs; host RAM 68,523,839,488 bytes; NVIDIA GeForce RTX 3090 Ti, 24,564 MiB. Pre-feature free disk was 250.88 GiB on E: and 249.23 GiB on G:. After feature preparation, free space was 229.6 GiB on E: and 249.3 GiB on G:.
- Exact-hash exclusion checked only white-list image bytes against authorized existing role hash receipts. There were zero duplicate white-list groups and zero exact cross-role hash conflicts; protected image bytes opened/rehashed: zero. No test score, threshold, prediction or truth had been opened at this lock point.

The calibration/recovery run itself will record actual elapsed wall/CPU time, process RSS, GPU peak allocation/reservation, exact state and event coverage, and local cache bytes in local-only receipts. Its per-object score and prediction receipts, whitelist, features, paths, and state snapshots remain local-only and are not publishable.


### Pre-score execution logger correction ? superseding script digest

The first state-audit invocation completed the porcelain_doll replay and all of its event/state checks, then exited while formatting a progress line because `flush=True` was attached to `json.dumps`. It produced no state receipt, no calibration score, no test prediction read, and no test truth read. The only code change moves the print flush argument to `print`. The analysis protocol is unchanged. Final state/calibration runner SHA-256: `986be66c246c706307da423baeba1d79102f79571b75fe3288502555bc3fe6c1`. This correction was recorded before any calibration scoring; both products will be audited again under the resulting lock hash.


### Pre-score state-audit aggregation correction ? superseding script digest

The next full audit passed all 114 porcelain_doll states and replayed all 113 sim_card_set events through its registered triggers, but the final coverage check used the shared cross-product receipt list as a per-product list and stopped before writing a recovery receipt. No calibration score, threshold, test prediction or test truth was accessed. The code now maintains separate per-product state-row lists and combines them only in the local combined receipt. The scientific contract is unchanged. Final state/calibration runner SHA-256: `5e93074b4d6e2b41afcd58354bf38a6e3c0efd3bf5b3a299d755520f807c41bf`. The complete two-product state audit must pass again under this lock hash before calibration scoring.
