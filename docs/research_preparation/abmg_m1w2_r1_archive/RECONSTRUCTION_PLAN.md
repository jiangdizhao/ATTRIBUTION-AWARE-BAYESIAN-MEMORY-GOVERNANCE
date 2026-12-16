# M1-W2-R1 Reconstruction Plan

**Run ID:** `20261216_01`  
**Plan frozen before model loading:** 2026-12-16 (Australia/Sydney)  
**Base:** fetched `origin/stage3-eg-famar-execution` at `56056fac6c95dc6c416635c13c4f545941cf5d95`  
**Products:** `porcelain_doll`, `sim_card_set` only.

## 1. Reusable inputs and identity checks

- The local M1-W1-R1 source contains each product's role manifest, label-blind query tape, initial-state receipt, final seals, sealed predictions, per-group scores, and feature manifest. Its actual image/feature vectors are absent; the prior run directory contains JSON/JSONL/CSV receipts only.
- Role/tape hashes match the R1 run manifest. Query event, group, camera, and stream-position joins were checked against the frozen role manifest; both products have 113 unique query identities and no repeated queried group. This uses the stored tape, not a regenerated seed-only sample.
- Each product has 758/757 five-view groups and 3,790/3,785 test views. Each has four fixed Support images and 64 fixed C64 images. The selected image paths all exist. Current train and test JSON byte hashes match the values already recorded in the local role manifest; exact identity hashes remain local-only.
- The allowed source JSON and image roots are read-only inputs. The feature pass will use only role-manifest image paths and will not parse labels, Mask paths, or Type. A selective label broker will skip non-selected metadata fields; it will disclose only a queried event's Binary value after that group's four-arm predictions are sealed, read that queried defect's Mask only after a Binary defect reveal, and defer all test Binary evaluation labels until the full stream seal. Type is not used.

## 2. Model and implementation contract

- Torch runtime: `D:\anaconda3\envs\torch\python.exe`, PyTorch 2.0.1+cu117, one CUDA device, NVIDIA GeForce RTX 3090 Ti (24 GiB).
- Pinned DINOv2 ViT-L/14 Reg4 checkpoint SHA-256: `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`; local Hub source tree SHA-256: `7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`. All six source-vendor pins pass.
- The frozen source uses the original 448 input / 392 crop path, Reg4 layers `[5, 11, 17, 23]`, 28×28 patches and 4,096 concatenated dimensions. The loaded backbone is FP16. The *verifiable R1 feature manifest and adapter* record encoded feature arrays as FP32 `[784,4096]`, while the Support/C0 bank is FP16. To preserve the executed numerical path, this reconstruction will cache full encoded feature maps as FP32 and preserve the native FP16 Support/C0 storage; it will not round encoded feature arrays to FP16 merely to match the task's rough storage estimate.
- The native 8,192×4,096 Support bank, 1,024-entry C1 capacity, original candidate scoring, C1 kernel/denominator, `β(E)` recipe, native distance gate, write clipping/minimum gate, merge/replacement rules, and normal writer remain unchanged.

## 3. Reconstruction and cache plan

1. Freeze the experiment identity and this plan before loading DINOv2. Reuse the original role manifest and tape, then verify the R1 final seals and all source/vendor/model hashes.
2. Encode one shared feature stream: all 7,575 test views, 128 C64 images, and the Support augmentation features required by the frozen bank builder. No backbone pass is repeated per arm. Compute image/feature hashes and the registered shape/dtype checks.
3. Persist test and C64 feature maps as local-only FP32 arrays; Support augmentations as the native FP16 tensors. During the online stream, persist each view's C0 score map, ordered Top-32 IDs/scores/dN/features and the maximum base score/location outside the corrected set. Keep a verifiable map from cache rows to the frozen event/tape identity.
4. Maintain one shared C0 normal bank and four independent C1 banks, all initialized from the same verified Support/C1 state. Save periodic restorable state checkpoints and exact per-event update deltas (vectors, signs, coefficients, positions, outcomes, candidate/source references and state digests). Save C64 inputs and the frozen R1 threshold-trigger calendar.
5. After each five-view group is sealed in all arms, reveal that group's tape feedback, then the queried defect Mask if Binary=1; update C0/C1 and threshold state for the next group. Never use a group label for another view's current prediction.

### Disk estimate and retention

- The task's FP16-only estimate is 45.3 GiB for test maps and 1.85 GiB for Top-32 vectors. The verified R1 adapter/manifest requires FP32 encoded features, so the full test maps are estimated at **90.6 GiB**; the 128 C64 maps add about **1.53 GiB**; Support augmentation tensors add about **0.20 GiB**; direct Top-32 vectors add about **3.70 GiB**. State snapshots, update logs, base maps, manifests and integrity receipts are budgeted at up to 20 GiB. Planning reservation: **120 GiB**.
- Before worktree creation, E: had 375.46 GiB free, G: source had 267.61 GiB free, and C: temporary storage had 64.38 GiB free. The temporary worktree is on C:; private feature/state caches and run output are on E: under the ignored, route-specific `outputs/research_abmg/m1w2_r1/20261216_01/`. No files will be written to the source dataset volume and no existing data will be deleted.
- Stop before extraction if route-local free space falls below 130 GiB or if the cache cannot be verified/recovered. Preserve all completed local caches; never put them in Git.

## 4. GPU and cumulative resource estimate

- M1-W1-R1 recorded 1,253.26 GPU seconds (0.3481 hours) for the same two products and three old branches; its 8-hour task cap had 7.6519 hours remaining after that recorded charge. The earlier v1.2 research-family ceiling is 30 GPU hours; counting the 0.3481-hour R1 charge plus the present 4-hour cap gives at most 4.3481 hours against that ceiling.
- Expected shared feature extraction plus four-arm scoring/calibration and snapshots: 0.7–1.5 GPU hours. Hard cumulative stop for this task: **4.0 GPU hours**, counted with synchronized CUDA timings and logged after each batch. CPU work is capped at 2 threads for sealing/evaluation; no new annotation.
- The portfolio-wide 600-hour actual remaining balance is not recorded in the repository. No known ABMG charge approaches the 30-hour research-family ceiling; the explicitly authorized 4-hour cap will not be exceeded or reset.

## 5. Consistency gates, experiment identity, and classification

- Verify source JSON hashes, role/tape file hashes, all frozen event-to-group/camera joins, 1,515 groups/7,575 views, 226 tape entries, Support/C64 membership and image existence; do not regenerate the tape from seeds.
- Verify checkpoint/vendor hashes, model layer IDs, input preprocessing, shape, dtype, finiteness, image/feature hashes, cache byte sizes and cache-to-identity recovery.
- Rebuild C0 from the fixed Support features and C1 from the recorded empty initial correction state. Compare the initial C0/C1/support digests, initial C64 scores, then the B0/B1 per-view scores, thresholds and update-state receipts with R1 using the recorded native absolute tolerance (`1e-4` for the original score/parity checks; exact hash equality for deterministic state/input receipts where available).
- Classify the result before using test labels: **R1 — VERIFIED_MATCHED_RECONSTRUCTION** only if the original identity/tape, key state trajectory and B0/B1 reference predictions/thresholds satisfy those checks. Otherwise use **R2 — NEW_MATCHED_DEVELOPMENT_RUN** if the authorized identity, event order and feedback sequence remain fixed; generate all four arms in the same new stream and do not mix old and new arm scores. Use **R3 — NOT_IDENTIFIABLE** only if authorized query identity/order/feedback or same-stream comparability actually fails.
- The primary endpoint remains two-product-equal full-stream object-group `AUROC(B-mask-fixed) − AUROC(B-count-fixed)`. Report the original B0 τ₀(t) common-threshold table first, then each arm's R1-rule C64 calibration table. Do not retune from test outcomes or replace the locked endpoint.

## 6. Stop conditions

Stop the affected replay if source/tape identity changes, a query mapping is absent/duplicated, a forbidden field/file would have to be accessed, an initial shared state cannot be established, full-stream predictions cannot be sealed before evaluation labels, cache hashes/shapes fail, GPU reaches 4.0 hours, disk drops below the reservation, or the authorized data/model/vendor is unavailable. A missing old feature cache alone is not a stop condition under the new authorization.
