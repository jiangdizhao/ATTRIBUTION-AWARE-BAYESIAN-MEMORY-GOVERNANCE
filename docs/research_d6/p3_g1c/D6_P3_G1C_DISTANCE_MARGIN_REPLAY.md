# D6 P3 G1C Distance-Margin Exploratory Replay

**Status:** EXPLORATORY_REPLAY_COMPLETE
**G1C baseline:** 08022731d63f1a68eb5489b41e3a3e6263691b3b
**Branch:** stage3-eg-famar-execution
**Private run:** outputs/research_d6/p3_g1c/distance_margin_replay_20261128_01/

## Question and scope

This replay tests whether the absolute difference between the nearest positive-anchor and negative-anchor global distances carries corrective-applicability information beyond the absolute distance to the nearest global anchor. It compares the archived G+C rule with one replacement rule:

    reuse the original global nearest-anchor label iff
    the original confidence gate passes and abs(d_P - d_A) >= tau

The candidate correction label remains the label of the original nearest global anchor. Only the scalar threshold tau is selected on D-cal. The original confidence cutoff and G1C group/product-equal harm constraint (<= 0.05) are retained. D-cal and D-eval use the registered G1C FIRST human attribute states; uncertain and not-applicable states are excluded from binary rates. Official OK/NG and defect-type metadata are not used.

D-eval had already served as a development evaluation in G1C, so these results remain exploratory and are not independent confirmation.

## Inputs and execution order

The run reused the frozen 120 G1A views, cached DINOv2 patch features, five historical X anchors and labels, H12 predictions, and the original G1C confidence gate. It recomputed all 600 query-anchor global distances using G1A's registered unit_mean and cosine-distance functions. For every view, the recomputed nearest-anchor identity, label and distance matched G1C Stage A.

Execution used four separate processes so D-eval labels were unavailable to prediction stages:

1. stage-a verified the G1C Stage-A seal, read the frozen roles, feature cache and old X anchor tape, wrote all-anchor distances and a label-free seal. Its audit hook rejects annotation/evaluator file opens.
2. calibrate read only D-cal FIRST labels after that seal. It applied the registered within-product group-equal and product-equal objective.
3. predict-deval wrote and sealed D-eval predictions after calibration. Its audit hook rejects G1B annotation and evaluator files.
4. evaluate read G1C's frozen D-eval item evaluation only after the prediction seal, then calculated aggregate and paired diagnostic results.

The actual commands were:

    & 'D:\anaconda3\envs\torch\python.exe' 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_01/replay.py' stage-a
    & 'D:\anaconda3\envs\torch\python.exe' 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_01/replay.py' calibrate
    & 'D:\anaconda3\envs\torch\python.exe' 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_01/replay.py' predict-deval
    & 'D:\anaconda3\envs\torch\python.exe' 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_01/replay.py' evaluate

The public runner is scripts/research_d6/p3_g1c/replay_distance_margin.py. Its repository root is resolved from Path(__file__).resolve().parents[3]. Output is independently resolved under outputs/research_d6/p3_g1c/, defaults to distance_margin_replay_20261128_02/, and cannot target the source G1C or G1A run. A non-empty output directory is refused. The runner retains the four-process seal order and checks that the G1C baseline is an ancestor of HEAD.

The archived runner was syntax-checked and its --check-paths mode passed while invoked by absolute path from C:\Users\rico\Downloads, confirming that __file__ resolves the repository root independently of the current directory. These checks did not rerun the scientific replay. A fresh replay can use:

    & 'D:\anaconda3\envs\torch\python.exe' 'scripts/research_d6/p3_g1c/replay_distance_margin.py' --check-paths
    & 'D:\anaconda3\envs\torch\python.exe' 'scripts/research_d6/p3_g1c/replay_distance_margin.py' stage-a --output-dir 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02'
    & 'D:\anaconda3\envs\torch\python.exe' 'scripts/research_d6/p3_g1c/replay_distance_margin.py' calibrate --output-dir 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02'
    & 'D:\anaconda3\envs\torch\python.exe' 'scripts/research_d6/p3_g1c/replay_distance_margin.py' predict-deval --output-dir 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02'
    & 'D:\anaconda3\envs\torch\python.exe' 'scripts/research_d6/p3_g1c/replay_distance_margin.py' evaluate --output-dir 'outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02'

The runner requires the local G1C snapshot and seals, G1A development_roles.csv, feature_manifest_retry_01.csv, the 120 selected per-image feature bundles, G1A historical anchor_features.npz, the G1C old-X event_anchors.csv, D-cal queue/annotations, archived G+C calibration, and (only in the final evaluator) G1C evaluation_r4/item_evaluation.csv. These prior artifacts and all item-level outputs remain local and Git-ignored. No images, masks, D-conf data, official defect types, GPU, training or feature extraction were used.

## Calibration

D-cal comprises 40 FIRST views from toy_brick and usb (20 views and 10 registered groups per product). There were 37 candidates: 36 finite observed margin thresholds plus Never Reuse. Eight finite thresholds satisfied product-equal harm <= 0.05; all eight had zero product-equal repair. The registered tie policy therefore selected Never Reuse (tau = NA, product-equal repair 0, harm 0). This selection was made before D-eval labels were opened.

The archived G+C absolute-distance threshold was 0.13427106796176047; the original confidence gate was unchanged.

## D-eval results

D-eval contains 80 views from four products: 23 Present, 55 Absent assessable, 2 Uncertain and 0 Not applicable. The binary support is 78 views; H12 was wrong on 38 and right on 40. Product macro BA is defined on three products because zipper has no Present examples.

| System | Repairs (groups) | Harms (groups) | FP | FN | Product macro BA |
|---|---:|---:|---:|---:|---:|
| H12 | 0 (0) | 0 (0) | 30 | 8 | 0.5167 (3/4 products) |
| Archived G+C | 2 (2) | 0 (0) | 28 | 8 | 0.5363 (3/4 products) |
| Distance-margin rule | 0 (0) | 0 (0) | 30 | 8 | 0.5167 (3/4 products) |

The archived G+C result reproduced 2 repairs and 0 harms. Both repairs were in terminalblock, in two registered groups. The calibrated distance-margin rule selected Never Reuse and therefore matched H12.

| Product | H12 BA | Archived G+C BA; repairs/groups; harms/groups | Distance margin BA; repairs/groups; harms/groups |
|---|---:|---:|---:|
| switch | 0.6000 | 0.6000; 0/0; 0/0 | 0.6000; 0/0; 0/0 |
| terminalblock | 0.5000 | 0.5588; 2/2; 0/0 | 0.5000; 0/0; 0/0 |
| woodstick | 0.4500 | 0.4500; 0/0; 0/0 | 0.4500; 0/0; 0/0 |
| zipper | NA | NA; 0/0; 0/0 | NA; 0/0; 0/0 |

Representative comprises 48 views from 24 groups (47 binary labels): BA was 0.4698 for H12, 0.4854 for G+C, and 0.4698 for the margin rule; G+C made one repair and no harm. Stress comprises 32 views from 16 groups (31 binary labels): BA was 0.6984, 0.7201 and 0.6984, respectively; G+C made one repair and no harm.

Relative to archived G+C, the margin rule added 0 repairs and lost 2 repairs (two groups, one product); it added 0 harms and avoided 0 harms.

## Paired applicability diagnostic

The diagnostic is restricted to binary D-eval views where the original confidence gate passed and the nearest anchor disagreed with H12. Pair comparisons are within product and H12-to-anchor flip direction, across different registered groups. Ties receive 0.5. This post-evaluation diagnostic did not select or change tau.

| Product | H12 to anchor | Views / groups | Repairable / harmful | Cross-group pairs | Larger margin prefers repairable | Smaller nearest distance prefers repairable |
|---|---|---:|---:|---:|---:|---:|
| switch | 0 to 1 | 15 / 9 | 6 / 9 | 53 | 32/53 = 0.604 | 23/53 = 0.434 |
| switch | 1 to 0 | 0 / 0 | 0 / 0 | 0 | NA | NA |
| terminalblock | 0 to 1 | 0 / 0 | 0 / 0 | 0 | NA | NA |
| terminalblock | 1 to 0 | 3 / 3 | 3 / 0 | 0 | NA | NA |
| woodstick | 0 to 1 | 0 / 0 | 0 / 0 | 0 | NA | NA |
| woodstick | 1 to 0 | 15 / 10 | 7 / 8 | 55 | 32/55 = 0.582 | 31/55 = 0.564 |
| zipper | 0 to 1 | 1 / 1 | 0 / 1 | 0 | NA | NA |
| zipper | 1 to 0 | 3 / 2 | 3 / 0 | 0 | NA | NA |

Across 108 comparable cross-group pairs, the tie-adjusted margin score was 64/108 = 0.593; the nearest-distance score was 54/108 = 0.500, with 0.5 as the reference. This is limited descriptive evidence that margin ranked repairable cases above harmful cases in the two mixed-outcome strata, while nearest absolute distance did not do so overall. It does not establish a deployable threshold: D-cal selected Never Reuse, and the D-eval analysis is exploratory.

## Private artifacts and integrity

Aggregate outputs are in the Git-ignored run directory. The detailed predictions, identities, labels, feature references and distance records remain local. run_manifest.json records the script and output hashes. All 12 G1C final evaluation artifacts checked against its prior integrity manifest retained their original hashes.
