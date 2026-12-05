# ABMG Previous-paper Provenance

## Source repository

- Repository: https://github.com/jiangdizhao/Memory-Governed-Online-Few-Shot-Anomaly-Detection.git
- Branch: `calibration-stagea-consolidated-20261114`
- Baseline source commit: `45f9ba81437003b519d1f217ba3268a5d2f13201`
- The M0 report records that the prior-paper working tree was already dirty. This archive did not reopen, clean, copy, or modify that checkout.
- M0 recovered source and receipts; a strict historical reproduction remains **NOT_RUN**.

## Recovered run and receipt findings

The existing M0 report records these source identities:

| Evidence | Recorded source/version |
|---|---|
| Original Real-IAD run 1 | `40d61c3e948bdb89088f70845d2562444066d6e3` |
| Original Real-IAD continuation | `a3688e87ac165866fa4c4ddb3501f96258500534` |
| Archived N-shadow supplement commit | `22919c588dad27e57290a16dea39322d59b96eff` |
| Supplement runner source commit | `55c8ef8f0d5807be58a5d085efdd6aeb9370ba50` |
| Supplement runner source SHA-256 | `ef07d1f4bb2d68f037cc566b1dc8c9a835736a8c335624523da8978f1699e2ce` |

M0 records 102/102 archived Stage A completion receipts as SEALED_COMPLETE: 36 refer to the first Real-IAD source, 54 to its continuation, and 12 to VisA. The existing aggregate audit reports 345,917 image events, 345,917 state digest/version matches, and 10,485 native query-event score checks. These are inherited report findings; the underlying protected receipts and identity lists are not part of this archive.

The November normal-information budget is **four Support normal images plus 64 distinct protected normal C64 calibration images per category**: 68 initial normal images, not a strict four-image-total study. C64 was used for calibration and commissioning and was not appended to the normal memory stores. No C64 identity, role manifest, or private feedback payload is included here.

## Recovered implementation and reuse seam

M0 identifies these prior-paper source modules and entry points:

- `experiments/calibration/final_benchmark/native_backend.py`
- `experiments/calibration/final_benchmark/runner.py`
- `experiments/calibration/r1_matched_correction_pilot.py`
- `experiments/calibration/r2_exp2a_c1_strength.py`
- `experiments/calibration/r6_capacity1024_audiojack_runner.py`
- `test_phase3_AIF_simplified_v22.py`
- `vmb_visionad_new.py`
- `experiments/v02_memory.py`
- `experiments/tmra_compact_memory.py`

The recovered November design uses DINOv2 ViT-L/14 Reg4, a fixed four-Support C0 bank, Top-32 patch candidates, the Greedy normal writer and state-consistent C64 calibration. Gaussian signed correction uses the `SignedCorrectionCodebook` path with the registered capacity wrapper. The M0 report does not fully map the exact SignedKNNFIFO defining file or B3 call site; those locations remain unresolved.

The M1-W1-R1 adapter is under `scripts/research_abmg/m1w1/`. It preserves the native scorer, group sealing and feedback order while adding Mask candidate admission and the B2 Type-aware nearest-merge refusal. The R1 run used the explicitly labelled `protocol_adapted_P0`: earlier porcelain journal/private-feedback receipts were incomplete and the historical query-role tape was unavailable, so a new query tape was frozen before examining that run's results. It is not a strict historical replay.

The adapter's current file hashes are listed in `ARCHIVE_INDEX.md`. R1's run manifest lacks full argv and a runtime workspace code hash. The current adapter hashes therefore do not prove byte-for-byte identity with the executed adapter version.

## Vendor dependency subset

R1 records six exact source files read from Git objects at baseline commit `45f9ba81437003b519d1f217ba3268a5d2f13201`. They are **not uploaded** in this archive; the ABMG code may therefore require those modules to be present before an independent clone can run an experiment. This archive supports source and research review but does not promise a standalone runnable checkout.

| Relative path | SHA-256 |
|---|---|
| `vendor/previous_paper_45f9ba8/test_phase3_AIF_simplified_v22.py` | `bfc871d5a9a32b2f5bdb9d7aab5177e702dec2e1110a6632f20bd13c20fcba30` |
| `vendor/previous_paper_45f9ba8/vmb_visionad_new.py` | `bd6545bf5ff63acce01792e5d42aa964c88e73fb59670febeb55f2d1139a409a` |
| `vendor/previous_paper_45f9ba8/experiments/v02_memory.py` | `3c4e247e3a41dc9acc8147a35aa892cf3f3571aca85beb4169809bd70ad48ae0` |
| `vendor/previous_paper_45f9ba8/experiments/tmra_compact_memory.py` | `2a76351e68aacf443e29e428255eba2e46eec3547351bcb721725662d0469644` |
| `vendor/previous_paper_45f9ba8/experiments/tmra_recurrence_core.py` | `3c61029cad93d24c4dcf470d26bb90fe1e1f174beb5ea25ad4fe42a9db370be2` |
| `vendor/previous_paper_45f9ba8/experiments/a0_a1_memory_methods.py` | `64bcf052a17335c82f2723ea4dc1e565e16e76f2fccec51c1934775bbdec8c15` |

The six files and the rest of the prior-paper repository are excluded from this push. Their source URL, commit, relative paths and hashes preserve attribution and traceability; any future redistribution requires a separate license review.

## Limits

- M0 is source/run provenance recovery and protocol adaptation, not a strict historical reproduction.
- The original shell invocation and full environment lock were not recovered.
- Protected Support/C64 identities, source role lists, event-level tapes, seals and private receipts remain local-only.
- The historical `source_pins.json` is intentionally excluded; it documents an earlier gate and does not prove R1's runtime version.
- No new experiment, replay, evaluator run, test, GPU work or data access was performed for this archive.
