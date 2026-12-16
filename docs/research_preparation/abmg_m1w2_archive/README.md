# ABMG M1-W2 Archive Index

**Archive date:** 2026-12-16  
**Question:** Does queried-defect Mask location improve future object-group detection over selecting the same number of original Binary-ranked candidates?  
**Status:** Existing sealed R1 reference reclassification completed; the registered B-mask-fixed vs B-count-fixed comparison was not executed and is not estimable. **Scientific ruling: INSUFFICIENT EVIDENCE.**

This archive contains aggregate analysis and method records only. It does not contain raw images, feature tensors, per-sample labels, unqueried Mask/Type data, protected-set data, or candidate-level private artifacts.

## Reading order

1. [M1W2_MASK_VS_COUNT_REPORT.md](M1W2_MASK_VS_COUNT_REPORT.md) — complete question, arm definitions, sealed reference results, conclusion, and limits.
2. [ANALYSIS_LOCK.md](ANALYSIS_LOCK.md) — original pre-analysis lock copied without changing its registered rules.
3. [COMMON_THRESHOLD_REFERENCE.json](COMMON_THRESHOLD_REFERENCE.json) — safe product-level aggregate output, including both threshold schedules and negative-group view diagnostics.
4. [REPLAY_REQUIREMENTS.md](REPLAY_REQUIREMENTS.md) — existing cache, missing inputs, minimum recovery requirements, and authorization boundary.
5. [`scripts/research_abmg/m1w2/evaluate_common_threshold_refs.py`](../../../scripts/research_abmg/m1w2/evaluate_common_threshold_refs.py) — used post-seal aggregate evaluator; it does not launch an experiment or emit row-level labels/IDs.

## Scope and provenance

- The source evidence is the already completed M1-W1-R1 `protocol_adapted_P0` run for `porcelain_doll` and `sim_card_set`; it is not a strict historical query-tape reproduction.
- The only new analysis here is one post-seal reclassification of existing B0/B1/B2 scores at each product/group's recorded B0 threshold, alongside the R1 own-threshold reference. No new stream, model replay, feature derivation, annotation, or data opening occurred.
- B0 and B1 are historical references. Their difference is not the registered spatial-position contrast. The M1-W2 primary arms remain unexecuted.
- The original R1 run directories and row-level sources are **local-only** under `outputs/research_abmg/m1w1/real_attempt_20261202_05/`. They are not part of this archive or commit.

## Status summary

| Item | Status |
|---|---|
| M1-W1-R1 | Complete and sealed for two authorized products; adapted P0 protocol |
| Existing R1 B0/B1 common-threshold reference reclassification | Complete; final-seal hashes and original-threshold confusion aggregates verified |
| B-mask-fixed vs B-count-fixed | Not executed; candidate/C0/C1 replay inputs are insufficient |
| Independent calibration of the two M1-W2 arms | Not evaluated; arm-specific C64 inputs are absent |
| Scientific conclusion | INSUFFICIENT EVIDENCE; neither spatial benefit nor practical equivalence is established |
