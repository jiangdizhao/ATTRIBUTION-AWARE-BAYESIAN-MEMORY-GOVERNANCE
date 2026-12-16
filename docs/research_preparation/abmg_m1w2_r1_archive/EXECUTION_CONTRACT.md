# M1-W2-R1 Frozen Execution Contract

**Run ID:** `20261216_01`  
**Base HEAD:** `56056fac6c95dc6c416635c13c4f545941cf5d95`  
**Research question:** With the same C0 normal trajectory, original candidates, feedback, positive candidate count and original write-strength rule, does Mask position improve future object-group detection over selecting the same count by original Binary rank?

## Frozen arms

- **B0:** all original native-admitted positive candidates `E`, using the original `β(E)` table.
- **B-count-fixed:** `m=|M|` is learned only after the legal query reveal; select the first `m` native-admitted candidates `H` by the original uncorrected C0 rank, ties by original order; use the corresponding per-position entries of the already computed `β(E)`. The arm receives no Mask coordinates or Type.
- **B-mask-fixed:** select `M={p∈E: Mask coverage(p)>0}`; use the corresponding entries of the same `β(E)` table. Do not renormalize after selection.
- **B1:** the existing Mask reference, selecting `M` and recomputing coefficients under the original post-selection `β(M)` path.

`E` is fixed before spatial selection and after the original native distance admission. `m` is counted before the minimum write-strength gate. If `m=0`, neither fixed arm makes a positive write. Negative-candidate handling, C0 normal updates, C1 capacity/kernel/shared denominator, native candidate gate, clipping, minimum write gate, merge/replace/skip logic and feedback order are common. Branch C1 states may naturally diverge; there is one shared C0 state.

## Prediction, threshold and endpoint rules

- Each stream group contains five camera views. All four arms predict and seal every view before that group's feedback is revealed. Group score is the maximum over all five views, including the maximum base score outside corrected Top-32 positions. Group truth is any positive view, and enters evaluation only after the full product stream seal.
- The first result table uses the current matched B0's pre-group `τ₀(t)` for all arms. The second uses separate arm-specific C64 scores, 0.90 higher quantile, and the original ±0.01 step cap on the frozen R1 recalibration trigger positions. The test labels do not set thresholds.
- Primary endpoint: the product-equal macro of per-product full-stream group AUROC differences, B-mask-fixed minus B-count-fixed. No endpoint switching. AP, BER, FPR/FNR, TP/TN/FP/FN, paired repairs/harm, flip counts, and block stability are secondary interpretation.
- Auxiliary comparisons: B0 vs B-count-fixed (count limitation), B-mask-fixed vs B1 (post-selection strength recalibration), and B0 vs B1 (historical overall reference). Historical R1 B0/B1 scores are never combined with new R2 arm scores.

## Identity classification

Determine R1/R2/R3 only after reconstructing frozen features, initial states, R1 trigger calendar and B0/B1 reference predictions. The decision uses the gates in [RECONSTRUCTION_PLAN.md](RECONSTRUCTION_PLAN.md). A failure to verify historical byte-identical runtime code alone does not cancel an otherwise valid R2 shared development run. No test label is inspected for this classification.

## Frozen R1 C64 trigger calendar

Before model loading, the legacy R1 feedback receipts were scanned with a selective JSON reader that decoded only `group_index` and whether `b3_recalibration` was null. No feedback label, Mask, Type, or write payload was decoded. The receipt file hashes and exact trigger positions are:

- `porcelain_doll`: SHA-256 `5e7bbdfc2211ba980c9955a24dba220cae17a560556b671d4c309dd983b1027c`; 113 triggers at group indices `1,5,10,24,29,34,35,38,39,45,46,47,55,58,63,68,69,81,92,106,107,114,119,124,143,144,154,164,168,174,177,183,187,188,190,202,207,208,214,218,223,226,227,242,244,248,250,253,258,273,288,293,321,332,337,338,341,344,345,354,355,372,385,393,404,420,421,427,428,444,450,456,463,464,471,477,481,488,530,532,534,535,536,538,546,554,578,591,593,594,595,608,610,615,620,621,629,640,645,647,648,649,685,710,712,720,722,724,727,736,740,744,746`.
- `sim_card_set`: SHA-256 `de43d606bfca2f8b9faf1ea3e2de7b36be6caf50cb1917be1b45b90c78db723f`; 111 triggers at group indices `1,5,10,11,24,29,34,35,38,39,45,46,55,58,60,65,68,69,81,92,100,106,107,119,124,126,128,143,144,154,159,164,165,168,177,179,183,190,202,208,218,223,226,227,232,239,244,248,258,259,265,283,288,293,319,321,332,338,341,345,348,355,370,371,372,385,415,420,428,444,450,452,464,471,476,487,493,529,531,533,535,537,541,542,553,577,590,592,607,614,619,620,623,635,638,639,644,647,648,655,678,684,711,719,721,723,726,735,739,743,745`.

At each listed position, recalibrate all four current arms after that group's authorized feedback and writes. Each arm uses its own current C64 scores, the 0.90 `higher` quantile, and the original ±0.01 step cap. No other position triggers recalibration.

For a queried defect with a missing or invalid official Mask, the inherited R1 Binary-only fallback is used consistently for B1 and both fixed arms: all native-admitted positive candidates receive the full `β(E)` table. Such events remain in the full-stream endpoint and are separately marked as having no observed spatial selection opportunity; no Mask position is imputed.

## Frozen temporal uncertainty and stability checks

- The primary product-level AUROC differences use a paired circular moving-block bootstrap with block length 25 registered object groups and 2,000 replicates. The primary interval for the equal-product estimand is the 2.5th and 97.5th percentiles of the replicate-wise mean of the two product differences. The paired groups remain together across arms.
- For temporal direction stability, each product stream is split into 10 contiguous, near-equal object-group blocks. A block AUROC difference is reported only when that block contains both classes.
- The same-state ranking diagnostic partitions each product into contiguous intervals with unchanged C0 normal and all four C1 numeric state digests. It reports only intervals with at least one positive and one negative object group, with their support and coverage.
- The first possible-divergence tail starts at the object group after the earliest valid queried defect where the pre-minimum-gate `M` and `H` candidate sets differ. Full-stream AUROC remains the primary endpoint.
