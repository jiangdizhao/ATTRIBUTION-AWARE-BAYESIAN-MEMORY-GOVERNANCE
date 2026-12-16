# Direction A — Proposed Relation vs. Nearest-Neighbor Experiment

**Status:** Proposed only; not pre-registered, implemented, or run.

**Current gate:** `INSUFFICIENT EVIDENCE`; target data and feedback exemplar criteria must be supplemented before execution.

This document preserves the comparison proposed in the 2026-12-16 Direction A task. It is a future protocol outline, not evidence that the experiment occurred. The prior A-I registration for Recursive Ridge and the G1C registration for anchor reuse remain unchanged and do not automatically register this new comparison.

## Scientific hypothesis

At an identical sparse-feedback budget, a continuously updated attribute relation on the frozen RC-Diff representation will reduce attribute error on product-held-out future groups more than nearest-neighbor label reuse. The gain should not be reproduced by moving only the intercept of the same initial predictor.

The hypothesis concerns fixed-budget future errors. It does not claim fewer annotation requests, time savings, or active-acquisition benefit.

## Proposed arms

All arms would share the same frozen DINOv2 cache, candidate ROI and context-ring construction, RC-Diff representation, D-fit initialization, initial scores `f0`, feedback groups, and event budget.

1. **Relation update:** use the A-I Recursive Ridge learner on RC-Diff, with `lambda=1`, D-fit-only frozen standardization, and the existing 0.5 decision threshold, provided the exact objective and initialization are verified on the new run inputs.
2. **Nearest-neighbor reuse:** use cosine 1-NN in the same RC-Diff space. Search only already revealed, assessable binary feedback from a different registered source group. Resolve equal distances by earliest feedback event. If no legal neighbor exists, retain `f0`. Do not disable the arm when it has valid reuse opportunities. If any confidence gate is retained, freeze it before target outcomes and report reuse coverage.
3. **Intercept-only diagnostic:** hold the initial predictor's slope fixed and update only its intercept from revealed feedback. For a unit-weight, equally penalized intercept objective, the task proposal gives `d = sum(y - f0(x)) / (n_fit + lambda + q)`, where `q` counts valid revealed binary feedback. Re-derive this expression if the actual objective, weights, or clipping differs; do not transfer `n_fit=52` mechanically to a different initialization.

The nearest-neighbor arm is a proposed same-information simple baseline. The distance-margin rule that selected Never Reuse in the G1C replay is not a replacement for this arm.

## Product roles and event order

Before any future target labels are opened, freeze product and registered-group roles:

- D-fit products define initialization and standardization.
- Feedback products supply the fixed, human-confirmed feedback stream.
- Calibration or parameter-selection products are separate and used only if a threshold or setting must be chosen. If all settings are fixed in advance, do not add a calibration step solely to optimize the observed result.
- Future evaluation products are disjoint from fit, feedback, and selection products. Product and physical/sample-key identities, known duplicates, and multi-view groups stay together within a role.

For every event, each arm predicts all views in the current event group and writes a prediction seal before the authorized feedback is revealed. It then updates using only the revealed, assessable attribute fields. Uncertain and Not-applicable remain unknown and never become negative labels. Future labels enter only the evaluator after all corresponding predictions are sealed. Evaluation views never update the learner or select parameters.

Record the actual feedback fields, event count, and annotation/query cost. The historical tape establishes event counts but does not provide a verified time-saving estimate; absent a measured cost, record `COST_UNKNOWN`. The fixed tape evaluates update quality at a matched budget and does not establish reduced requests or time cost.

The historical A-I X tape may inform a development design, but its already exposed target products cannot serve as independent confirmation in a new claim. G1C calibration products and thresholds are not silently reused as this study's calibration contract.

## Outcomes proposed by the task

The proposed primary endpoint is product-macro BER difference at the last equal feedback-budget point:

`BER(nearest neighbor) - BER(relation update)`.

Within each product, compute class-specific view error by registered group, average groups equally within each supported class, then average the two class errors. Preserve view-level labels; do not replace them with group-majority labels.

Report positive/negative support, FPR, FNR, AUROC, repair and harm counts/rates relative to the same `f0`, nearest-neighbor reuse coverage, and changes relative to the common initial prediction. Show each product, leave-one-product sensitivity, and uncertainty clustered at product and registered-group levels. A view, repeat, or checkpoint is not an independent product.

The practical minimum BER gain and allowed harm bound are **not registered**. They must be specified before future target outcomes are accessed. If they remain unspecified, report descriptive differences and uncertainty without a support/no-increment claim.

## Registration status and preserved rules

| Item | Status |
|---|---|
| A-I `lambda=1`, threshold 0.5, D-fit standardization, and original W/X role definitions | Registered for the earlier A-I comparison; not automatically transferred to this new relation-vs-nearest-neighbor question. |
| G1C threshold selection and harm limit | Registered for G1C memory reuse only; not transferred to this proposal. |
| Relation-vs-nearest-neighbor primary endpoint and the three-arm comparison above | Proposed by the 2026-12-16 task; not previously registered and not run. |
| Minimum practically meaningful improvement and harm tolerance | Unspecified; required before a future confirmatory evaluation. |
| Data split, target products, feedback exemplar roles, event tape, and run manifest | Not available for this proposed new comparison. |

## Data boundary and stop conditions

Use only a separately authorized source-side product/group allowlist and a matching frozen DINOv2 cache. Do not open D-conf, old target folds, Mint/PCB, sealed/HOLD, or other protected assets. Do not use official defect types as attribute truth. Do not transfer P3 Point coordinates to E2-A1 images or use Point locations as negative supervision.

Stop before fitting if no disjoint target products with both assessable classes and registered groups are available; if required features or human labels are absent; if feedback examples cannot be assigned their pre-frozen typical/boundary roles; or if the product-level precision target and harm boundary cannot be defended. The current feasibility review meets the stop condition: the eligible unexposed target product count is zero in the reviewed scope. No experiment should start until the recovery conditions in the feasibility report are satisfied and the new protocol is frozen.
