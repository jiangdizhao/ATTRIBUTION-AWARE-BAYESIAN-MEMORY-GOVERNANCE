# Direction A — Relation Update vs. Nearest-Neighbor Reuse: Feasibility Report

**Review date:** 2026-12-16

**Branch reviewed:** `stage3-eg-famar-execution`
**Decision:** `INSUFFICIENT EVIDENCE` — stop before the paired experiment.

## Executive finding

The available records do not establish whether an attribute-relation update improves future predictions on independent products beyond nearest-neighbor reuse, or whether any change exceeds an intercept-only shift. No archived A-I-R1 or later relation-vs-nearest-neighbor experiment was found. The available A-I results compare Recursive Ridge with No-update, while G1C tests hard-label memory reuse. Neither supplies the missing paired comparison.

Within the inspected, previously authorized cache and exposure scope, the number of eligible **unexposed target products is zero**. The existing A-I X and G1C/P3 evaluation products have already been evaluated and exposed. They may support development reasoning, but cannot be relabeled as independent confirmation. This is a data and identifiability limitation, not evidence that the algorithm failed.

## Scope and evidence sources

The review used the current research handoff, the P1-A/A-I archive, the G1C development reports, and aggregate role/support records in the existing A-I output area. The inspected feature role index contains only D-fit and D-dev entries. The review did not open new images, masks, D-conf, sealed/HOLD data, or per-item future-label records, and did not run a model or experiment.

The checked cache scope was E2-A1's 102 registered feature entries (54 D-fit, 48 D-dev) and the previously exposed P3/G1C development cache. This is not a census of all products or files in the underlying industrial datasets. Metadata-only product candidates without registered image features and human attribute support do not qualify as target products for this comparison.

## Existing work and its limits

| Existing work | Verified status and aggregate result | Relevance to this question |
|---|---|---|
| A-I-R1 | The current handoff says `PROPOSED / NOT_RUN`; no separate A-I-R1 contract or implementation was found in the scoped archive paths. | No direct relation-vs-nearest-neighbor result exists. |
| A-I | `INCONCLUSIVE`, development-only. In X, RC-Diff Recursive Ridge at checkpoint 12 changed product-macro BA from 0.5111 to 0.6500 and AP from 0.7528 to 0.7620 versus its B0 No-update control. It repaired 4/13 H-origin errors, harmed 0/8 H-origin correct views, across 3 products and 12 registered groups (21 binary views). | This is not a nearest-neighbor comparison and contains no intercept-only arm. The fixed future probe has already been evaluated. It cannot answer the current question. |
| G1C | `G1C_COMPLETE_DEV`. G+C made 2 repairs and 0 harms on D-eval; both repairs were negative-anchor changes in `terminalblock`, across two registered groups. | This is a finite, localized memory-reuse result, not an online attribute-relation update. |
| G1C distance-margin replay | The D-cal selection chose `Never Reuse`: all 8 finite thresholds satisfying the registered harm constraint had zero repair. On D-eval, archived G+C reproduced 2 repairs/0 harms; the margin rule made 0 repairs/0 harms. | The margin rule's no-reuse result is not an effective nearest-neighbor baseline and cannot be the only comparator. |

G1C's D-cal contained 40 views from two products and 20 registered groups. Its D-eval contained 80 views from four products and 40 registered groups: 23 Present, 55 Absent-assessable, 2 Uncertain, and no Not-applicable. Binary support was 78 views; the zipper product lacked Present support. All these G1C roles and labels are already exposed. The G+C calibration threshold and D-cal selection rule belong to G1C and are not automatically transferable to this proposed comparison.

Additional A-I development context from the archived report: X/Global CLS stayed at BA 0.5000 while AP changed from 0.6443 to 0.6884, with no repairs or harms; X/Context changed BA 0.5667→0.5944 and AP 0.8120→0.8630, with 2 repairs and 1 harm. In W, Global CLS changed BA 0.5000→0.6875 with 12 repairs and 3 harms. A-I ran B0 and Recursive Ridge, not MIL. Its 286-row checkpoint table is a fixed future-probe snapshot, not a complete deployment-stream prequential evaluation.

Within X/RC-Diff, product support and BA were: sim_card_set 6P/2A, BA 0.5000→0.7500 (3 repairs/0 harms); toothbrush 3P/2A, BA 0.5000→0.5000 (0/0); transistor1 3P/5A, BA 0.5333→0.7000 (1/0). This product variation is versus B0 and does not estimate the proposed relation-vs-nearest-neighbor effect.

## Available product and group roles

The following counts come from prior aggregate records and feedback seals. P/A/U denote Present / Absent-assessable / Uncertain. Product separation below describes the original A-I X role map; it does not reverse the later exposure of those results.

| Role | Products and aggregate support | Registered groups and exposure |
|---|---|---|
| A-I D-fit | 54 images from capsule (9P/8A/1U), metal_nut (10P/7A/1U), and wood (8P/10A/0U): 27P, 25A, 2U total; 52 binary labels used for initialization. | The A-I representation index has no D-fit `sample_key` values, so registered physical-object group support cannot be verified from that index. These are already exposed initialization data. |
| A-I X feedback | 12 events, 7P/5A, from porcelain_doll (4 events, 3P/1A), u_block (4, 1P/3A), and usb_adaptor (4, 3P/1A). | 12 registered groups, four per product. These events were already used in A-I. The original annotation schema has `state`, `confidence`, and free-text `notes`, but no structured, pre-frozen tag distinguishing typical positives from near-boundary negatives. |
| A-I X future candidates | 24 views across sim_card_set (6P/2A binary), toothbrush (3P/2A), and transistor1 (3P/5A): 21 binary views and 3 Uncertain. Product summaries show binary evaluation support in 4, 3, and 4 groups respectively. | 12 registered groups total; the binary-support metric covers 11 groups. These target products were disjoint from X feedback products in the original protocol, but were evaluated in A-I and are not fresh confirmation products. |
| New calibration role | None is registered for this relation-vs-nearest-neighbor comparison. | If every setting remains fixed, calibration may be unnecessary. If a threshold or gate is selected, that selection needs a separate product-level role. The previously used G1C D-cal products are not a fresh calibration set for this comparison. |
| Eligible unexposed target role | **0 products, 0 groups, 0 labeled views** in the reviewed, authorized feature cache. | Other product metadata does not substitute for human labels, group identities, and a registered matching feature cache. No wider dataset census was performed. |

The D-fit and A-I X feedback product names are disjoint from the A-I X future product names. That separation was valid within the original A-I split. The future labels and results have since been read and analyzed, so this split is historical development evidence rather than an independent target set for a new claim.

## Labels, points, and caches

- The A-I labels use the four-state attribute protocol. Uncertain and Not-applicable are not binary negatives. Available annotation schemas include confidence and free-text notes, but no pre-registered categorical field for “typical abrasion” or “near-boundary assessable absence.” Assigning those categories now from outcome-aware review would be post hoc; this review did not do so.
- P3/G1C has 23 valid Present points from 14 registered groups. P1-A reports zero exact source-image overlap between P3 and E2-A1. These points cannot be moved to E2-A1 images. They are positive-only and do not provide local negative supervision. A same-image ROI-versus-human-point diagnostic is therefore unavailable for the A-I learning images.
- In the separate P3 localization diagnostic, Novelty ROI hit 1/23 points (4.3%) versus a 1.0% mean random-window hit expectation. Mean ROI-center distance was 193.2872 px versus 196.0347 px for the random reference, a 2.75 px difference. This is weak localization evidence on a different image set; it neither validates a region detector nor evaluates the current relation-vs-nearest-neighbor question.
- A-I used cached DINOv2 features for its 102 registered E2-A1 entries. A DINOv3 cache was also recorded in the earlier preparation audit, but A-I did not use DINOv3. The new comparison requires the same frozen DINOv2 feature and RC-Diff representation contract; no eligible unexposed target products with that registered cache were found in scope.
- Detailed identity manifests, `representations.npz`, per-item predictions, human label joins, feedback records, and trajectory receipts remain local-only under `outputs/research_d6/p1a_context/`. P3/G1C item-level labels, identities, and predictions remain local-only under `outputs/research_d6/p3_g1c/`. No such files are included in this report.

## Stop reason

Three required conditions are unmet:

1. There is no unexposed target product with the required feature cache and human attribute support in the inspected authorized scope.
2. The existing feedback labels do not carry a pre-frozen, auditable distinction between typical positive examples and near-boundary negative examples.
3. No direct paired relation-vs-nearest-neighbor effect or variance estimate exists. The earlier A-I change is versus B0; G1C is an anchor-reuse study. Neither estimates the primary paired effect or establishes whether an intercept-only control reproduces it.

No minimum-important-effect threshold or harm tolerance was previously registered for this new comparison. The G1C harm limit is specific to its own calibration contract. Since no relation-vs-nearest-neighbor paired effect and product-level variance are available, a defensible exact product/group sample size cannot be estimated. The current A-I evidence spans only three X target products and shows product-level heterogeneity versus B0; that is insufficient to estimate the new paired variance. This review does not invent a sample-size claim.

## Minimum recovery conditions

1. Before viewing target images or labels, freeze a target-product and registered-group allowlist that is disjoint from D-fit, feedback, and any parameter-selection products. The minimum logical condition for a cross-product endpoint is multiple target products with both binary classes represented across distinct groups. Three or more fresh products would allow a basic check of product-to-product variation, but this is a screening floor, not a powered sample-size recommendation.
2. Obtain explicit authorization for the selected source-side target images and matching frozen DINOv2 spatial-feature cache. Record source identity, feature-manifest hashes, physical/sample-key grouping, and exposure status. Do not use D-conf or other protected data as a shortcut.
3. Before target outcomes are available, document the feedback exemplars' human basis and distinguish typical positives from boundary negatives using a fixed annotation rule. Preserve uncertain and Not-applicable as non-binary states.
4. Before any new target evaluation, specify the smallest practically meaningful product-macro BER gain and tolerated harm. Without this, only descriptive paired differences and uncertainty ranges are available; a formal power calculation is not justified.

Until these conditions are met, the supported conclusion remains `INSUFFICIENT EVIDENCE`. This decision is about current data availability, exposure, and identifiability; it is not an algorithm failure finding.

## Local-only evidence records

The reports and aggregate files cited above are documented in the repository. The following detailed materials are intentionally not part of this GitHub archive:

- `outputs/research_d6/p1a_context/representation_index.csv`, `representations.npz`, private label-use and label-join files, per-item predictions, feedback event details, and `trajectory_receipt.json`.
- `outputs/research_d6/p3_g1c/` item-level annotations, protected identity mappings, predictions, point coordinates, and raw distance replay records.
- Original human annotation CSVs, images, masks, feature tensors, model weights, D-conf, sealed/HOLD, old target, and other protected collections.

These local-only files were not copied into this archive. No local absolute filesystem path is required to interpret the findings.
