# M1-W5-D0 | Fixed-trajectory diagnosis

**Execution PASS for D0.1, D0.2 and D0.3. W4-R2 remains FPR_CONSTRAINT_NOT_MET.** This is a retrospective decomposition of two exposed Real-IAD development streams. W3 and W4-R2 share scores. No independent confirmation or new operating point is implied.

## 1. The lower FNR depends on the effective threshold

B denotes B-cap and M denotes B-mask-fixed. The first digit chooses the score (0 B, 1 M), the second the recorded threshold (0 B, 1 M). The cross cells swap one scalar at a fixed object and time. Positive means score >= threshold. Both arms follow the same refresh calendar within each product.

| Stream | Cell | TP | TN | FP | FN | FPR % | FNR % | BER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Porcelain | 00 | 341 | 213 | 28 | 176 | 11.62 | 34.04 | 22.83 |
| | 10 | 326 | 231 | 10 | 191 | 4.15 | 36.94 | 20.55 |
| | 01 | 428 | 182 | 59 | 89 | 24.48 | 17.21 | 20.85 |
| | 11 | 402 | 213 | 28 | 115 | 11.62 | 22.24 | 16.93 |
| SIM | 00 | 451 | 217 | 32 | 57 | 12.85 | 11.22 | 12.04 |
| | 10 | 440 | 231 | 18 | 68 | 7.23 | 13.39 | 10.31 |
| | 01 | 477 | 207 | 42 | 31 | 16.87 | 6.10 | 11.48 |
| | 11 | 459 | 225 | 24 | 49 | 9.64 | 9.65 | 9.64 |
| Equal product | 00 | | | | | 12.23 | 22.63 | 17.43 |
| | 10 | | | | | 5.69 | 25.16 | 15.43 |
| | 01 | | | | | 20.67 | 11.66 | 16.17 |
| | 11 | | | | | 10.63 | 15.94 | 13.29 |

W4-R2 B minus M FNR is +6.686821 pp, published conditional 95% interval [+4.81, +8.68] pp. Three of four actual endpoints exceed 10% FPR. The conditional interval is inherited, with no new resampling. Score-only W4 AUROC/AP references for B and M respectively are 0.86264/0.93033 and 0.89387/0.94607 on porcelain, 0.94925/0.97440 and 0.95718/0.97877 on SIM. Ranking and decisions at a given threshold answer different questions.

**Two paths.** Each row gives later minus earlier error rates in percentage points. Gross columns show increases / decreases, both as positive magnitudes, equal product weighting. Each path totals −1.6064 FPR, −6.6868 FNR and −4.1466 BER pp before display rounding.

| Step | Change | Gross FPR | Gross FNR | Net FPR | Net FNR | Net BER |
|---|---|---:|---:|---:|---:|---:|
| 00 → 10 | score | 0 / 6.546 | 3.212 / 0.679 | −6.546 | +2.533 | −2.006 |
| 10 → 11 | threshold | 4.939 / 0 | 0 / 9.220 | +4.939 | −9.220 | −2.140 |
| 00 → 01 | threshold | 8.440 / 0 | 0 / 10.973 | +8.440 | −10.973 | −1.267 |
| 01 → 11 | score | 0.201 / 10.247 | 4.675 / 0.389 | −10.046 | +4.286 | −2.880 |

Holding either threshold series fixed, swapping in M scores reduces FPR and **raises** FNR in both products. Threshold substitution moves both rates in the other direction. The magnitudes depend on order, so the paths do not identify a unique causal share.

**Endpoint flips.** Sufficient means that a scalar substitution alone changes 00. Either means each substitution suffices independently. Joint means both are required. Denominators are B counts in the starting class.

| Product | Transition | Flips / starting | Score only | Threshold only | Either | Joint |
|---|---|---:|---:|---:|---:|---:|
| Porcelain | FP → TN | 9/28 | 9 | 0 | 0 | 0 |
| | FN → TP | 66/176 | 0 | 57 | 6 | 3 |
| | TN → FP | 9/213 | 0 | 9 | 0 | 0 |
| | TP → FN | 5/341 | 5 | 0 | 0 | 0 |
| SIM | FP → TN | 12/32 | 12 | 0 | 0 | 0 |
| | FN → TP | 18/57 | 1 | 17 | 0 | 0 |
| | TN → FP | 4/217 | 0 | 3 | 0 | 1 |
| | TP → FN | 10/451 | 10 | 0 | 0 | 0 |
| Both | Repairs | 105/293 | 22 | 74 | 6 | 3 |
| Both | Harms | 28/1222 | 15 | 12 | 0 | 1 |
| Both | All flips | 133/1515 | 37 | 86 | 6 | 4 |

Net +77 correct. Of 13 new FP, 10 had both score and threshold down (8/9 and 2/4). Of 15 new FN, zero had both up. All 15 had both down. There were 1,382 unchanged endpoints, with 29 score crossings offset by thresholds, 62 threshold crossings offset by scores and 1,291 with neither crossing. Among shared errors, the threshold offset 11 possible FP repairs and the score offset 33 possible FN repairs. Winning camera changed in 151/758 and 88/757 objects, with zero tied winning cameras in either arm. No B winning patch was recorded or inferred. [Detailed tables](TABLES.md) include stable decisions, timing and distributions.

## 2. Fixed-threshold return toward shared C0

For every one of the 3,920 positions let b be shared C0 and s the archived M endpoint. C0 is distinct from B. With independent patch coefficients in [0,1], L = max min(b,s) and U = max max(b,s) over all positions. Different positions can win. L >= M threshold forces positive, U below it forces negative. The other objects are mutable. These are oracle limits. A shared gate could have substantially less latitude.

| Product | M class | Forced positive | Forced negative | Mutable / total |
|---|---|---:|---:|---:|
| Porcelain | FP | 25 | 0 | 3/28 |
| | FN | 0 | 86 | 29/115 |
| | TN | 0 | 182 | 31/213 |
| | TP | 334 | 0 | 68/402 |
| SIM | FP | 17 | 0 | 7/24 |
| | FN | 0 | 33 | 16/49 |
| | TN | 0 | 203 | 22/225 |
| | TP | 422 | 0 | 37/459 |

Overall opportunities are 10/52 FP and 45/164 FN. Exposure is 53/438 TN and 105/861 TP, including **69/105 past repairs** (49/75 and 20/30). These are alternative possibilities, not realized gains or losses.

| Product | Best FP,FN (total) | Worst FP,FN (total) | FPR floor | FNR floor | Fixed M threshold, 10% FPR |
|---|---|---|---:|---:|---|
| Porcelain | 25,86 (111) | 59,183 (242) | 25/241 = 10.37% | 86/517 = 16.63% | IMPOSSIBLE |
| SIM | 17,33 (50) | 46,86 (132) | 17/249 = 6.83% | 33/508 = 6.50% | NOT_RULED_OUT_BY_BOUND |

Each allows 24 FP. Porcelain needs four repairs plus one per new FP, but only three are mutable. SIM already has 24 and must offset every new FP. Neither product's historical B endpoint can become compliant by changing M. The bound does not cover independently recalibrated thresholds or a score increase beyond both endpoints.

## 3. Necessary-condition screen for weak positive dilution

Score sensitivity compares 00 vs 10 at the B threshold and 01 vs 11 at the M threshold. For new FN, counts in B only / M only / both / neither order are **0/0/5/0** and **0/0/10/0**. Thus all 15 are sensitive, all score-alone sufficient, zero joint-only. In general a joint-only flip would count as sensitive at M. Shared FN have 0/24/0/86 and 0/9/0/30.

The pinned Gaussian weights include kappa, with D = 1e−6 + sum(w). At a fixed snapshot, deleting one anchor changes C by w_j(C−beta_j)/(D−w_j). Inserting one changes C by w_new(beta_new−C)/(D+w_new) only if nothing else changes. Neither identity models replacement, merging or a changed learning history. Admission at f = 0.02−1e−5, clipping at 0.20 and same-sign convex merging imply that a positive anchor can raise the readout on deletion only if C > f. To cross, a single position must also have s < tau and b+0.20 >= tau. C is the stored FP32 correction. The numerator is never estimated by subtracting rounded endpoints.

| Product / FN stratum | Objects | Positions | s < tau | C > f | b+cap >= tau | Joint positions | Eligible objects | Signatures / views |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Porcelain new, both | 5 | 800 | 800 | 3 | 800 | 3 | 3 | 3 / 3 |
| SIM new, both | 10 | 1600 | 1600 | 8 | 1600 | 8 | 5 | 5 / 7 |
| Porcelain shared, M only | 24 | 3840 | 3840 | 49 | 3840 | 49 | 17 | 13 / 25 |
| Porcelain shared, neither | 86 | 13760 | 13760 | 141 | 13760 | 141 | 46 | 35 / 63 |
| SIM shared, M only | 9 | 1440 | 1440 | 34 | 1440 | 34 | 4 | 4 / 7 |
| SIM shared, neither | 30 | 4800 | 4800 | 43 | 4800 | 43 | 16 | 15 / 30 |

All selected positions were included irrespective of the winner. No ambiguous candidates under the frozen FP32 guard. Seven new FN (2 porcelain, 5 SIM) fail this narrow necessary condition even with the guard. The remaining 8/15 have 11 candidate query positions in 10 views. The shared comparator also passes often (83/149, 267 positions, 58 distinct signatures). This screen is not specific to new harm.

For t = tau−b > C > f, crossing requires alpha = w_j/D >= (t−C)/(t−beta_j) >= (t−C)/(t−f). Across the eight eligible objects the minimum required lower bound per object has quartiles **79.45%, 93.32%, 96.53%**. The median candidate shortfall tau−s is 0.04761. These are requirements. Actual weights, nearby anchors, sign mix, maximum similarity, conflicts, source writes and never-written outcomes remain UNKNOWN.

**Later scope only.** The private join identifies the 3 + 5 distinct R2 pre-score signature references and 3 + 8 selected query positions. Budget one state read per distinct signature with reuse. R2 signatures cover shared C0 and four banks, so distinct signatures need not imply distinct M contents. Direct availability is UNKNOWN. At full capacity eight FP32 M banks of 1,024 prototype vectors (4,096 dimensions) plus beta, radius and kappa would occupy 134,316,032 bytes. Eleven original FP32 queries need 180,224 bytes and up to 46,137,344 dot-product MACs excluding kernel and normalization overhead. An exact object check must account for all 1,280 selected positions across these eight objects and competing maxima. State access, recovery and attribution would require separate decisions. None was attempted.

## Evidence-ranked question for review

**T first. Does the same score versus threshold trade-off recur on independently observed streams under a common frozen calibration protocol?** Threshold-only substitutions account for 74/84 FN repairs and 12/13 new FP. Fixing either threshold reverses the apparent FNR advantage of M scores in both products. The strongest contrary evidence is that all 15 new FN and all 21 FP repairs are score-only. Thresholds cannot explain all harm. A reproducible reduction in FNR from M scores at both fixed threshold series on independent streams would falsify this direction of the trade-off. The minimum missing measurement is paired scores, realized threshold dates and later independent Binary outcomes on those streams. The reason for historical FPR excess remains UNKNOWN.

P cannot meet the porcelain limit and risks prior benefits. SIM has latitude but low absolute kernel support remains unmeasured. S survives only as a narrow possibility. The smallest mechanistic discriminator would be actual positive beta and normalized weight share at the 11 positions. Failure to attain the necessary shares would rule out single-positive deletion there. A sign-separated maximum would also change pooling and kappa use. W remains untested, with write-side C0 Top-32 versus Mask-first eligibility distinct from read-side Top-32. A past Mask constrains evidence on its source object. It cannot establish future applicability or retention.

**NOT_RUN.** Any later readout comparison should first hold snapshots identical, then compare against simple Mask-fixed with the same Mask, candidates, coefficients, feedback timing, C0, C1 capacity and calibration protocol. Keep B versus M separate from that same-Mask contrast, independent calibration, unexposed validation and equal-human-minutes Binary evaluation. Applicability and retention require independent later feedback. One object label cannot validate every anchor and adjacent patches of a Mask are dependent. No annotation-time benefit is established.
