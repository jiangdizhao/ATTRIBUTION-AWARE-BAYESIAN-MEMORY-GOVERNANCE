# ABMG M0 / M1-W1 Archive Index

**Archive date:** 2026-12-06
**Route:** Attribution-Aware Bayesian Memory Governance (ABMG)
**Research plan:** Last Paper multi-route strategy v1.2
**Evidence policy:** Existing reports and campaign aggregates only. No new experiment, evaluator, test, GPU run, replay, feature extraction, or data access was performed for this archive.

## Research status

| Work | Status | Record |
|---|---|---|
| M0 Previous-paper Baseline Recovery | Source and run provenance recovered with limits; strict historical reproduction **NOT_RUN** | The archived M0 report distinguishes source recovery, code audit and protocol adaptation from a historical rerun. |
| M1-W1 Synthetic | Synthetic mechanism path and engineering checks completed; no Real-IAD result | The report records 8 fictional groups, 40 views, 3 fictional queries and 12 tests passed. Tests were not rerun for this archive. |
| M1-W1-R1 Real-IAD | Two authorized source-side products completed under **protocol_adapted_P0** | 1,515 registered groups, 7,575 views and 226 Binary Feedback events; 92 queried defects had valid Mask feedback. This is not strict replay of the historical query tape. |
| M1-W2 | **PROPOSED / NOT_RUN** | No dedicated M1-W2 contract or execution record was found. |

## Archived reports and aggregates

Raw reports remain local and unchanged. The archive copies below remove local machine paths, protected identity and event hashes, and local run-artifact paths. Aggregate results, protocol, methods, limitations and negative findings are retained.

| Repository path | Bytes | SHA-256 | Source/status |
|---|---:|---|---|
| `docs/research_preparation/abmg_m1w1_archive/M0_PREVIOUS_PAPER_BASELINE_RECOVERY.md` | 25,931 | `7afd1fe128272a27fb2f011b5687df03451f2d0ef3a552bfefa73cbf9f995d42` | Sanitized copy of local M0 report |
| `docs/research_preparation/abmg_m1w1_archive/M1W1_EVIDENCE_ADMISSION_AND_CONSOLIDATION.md` | 8,724 | `392b075e2c61be5aebd7a1ca6418598f9d35a8dcd9b0912ae085040f173104a0` | Sanitized synthetic-stage report |
| `docs/research_preparation/abmg_m1w1_archive/M1W1_R1_REAL_DATA_EXPERIMENT.md` | 12,902 | `07d56332de4032f433030d38401f435467cbbae86b2ec6ca1afbdb8a737dc6bd` | Sanitized copy of local R1 report |
| `docs/research_preparation/abmg_m1w1_archive/campaign_metrics_summary.json` | 8,217 | `27bd4dc59a8091747802accc2ae68cf84fbe639dd2af8837e1178abfa67d8658` | Approved existing aggregate fields; absent unique-event count remains null |
| `docs/research_preparation/abmg_m1w1_archive/candidate_write_summary.csv` | 1,288 | `9c8772a63e4eef2ceaaa29a989443c0e444af2a17d49f729f61c59313bde8628` | Product/branch candidate and write counts |
| `docs/research_preparation/abmg_m1w1_archive/BASELINE_PROVENANCE.md` | 5,622 | `40d6bbc00ea968e5ace3a2c7e6b30615f291fd545746a182d5fa835b1d25d93f` | Previous-paper source, run receipts and vendor provenance |

The M0 report and R1 report retain their original conclusions and failure/limitation records. In R1, B1 improved AUROC/AP and reduced BER on the two products with higher FPR; B2 matched B1 and had zero Type-address merge refusals. This archive does not attribute the Mask result to an independent address-mechanism effect.

### Candidate-count semantics

The archived CSV preserves the recorded per-product/per-branch counters. The existing field definitions in `scripts/research_abmg/m1w1/core.py` show that:

- 2,944 is 92 valid Mask-feedback events times 32 candidate slots; 593 is the recorded count of positive Mask overlaps with Top-32 candidates, before native-gate filtering.
- 7,232 is 226 feedback events times 32 pre-spatial candidates; 4,881 is the recorded `native_candidates_after_spatial` total.
- The selected-after-spatial count also requires the native gate. The `candidates_removed_by_mask` counter is before-candidate count minus selected count and therefore includes native-gate and Mask filtering effects. It is not a pure geometric Mask-only reduction.

## ABMG implementation files in this archive

These are current working-tree code hashes, not a runtime code-hash receipt for R1.

| Repository path | Bytes | SHA-256 |
|---|---:|---|
| `scripts/research_abmg/m1w1/__init__.py` | 87 | `f3459b3b82f2ae11fbf4977b4185be0d22af30fb054a3fd673f345f83c40c116` |
| `scripts/research_abmg/m1w1/core.py` | 31,798 | `bf13bf7a71f604ab0d03c0956fe2a7028b5ada9e93d09e8b4971d28d82646604` |
| `scripts/research_abmg/m1w1/eligibility.py` | 3,544 | `67464be17bf41b3f8af20878925073e662c31182a70881cef06ac09ae7d4569c` |
| `scripts/research_abmg/m1w1/native_runtime.py` | 19,386 | `eb015a2d334404bb149455a3a5e165e9c5afa61e1c861567c46cee93fdf315f0` |
| `scripts/research_abmg/m1w1/native_writer.py` | 4,480 | `82a24ae1573233048fe0879e244dceb0b8f371f98b8c9f33cfb1323a4e8d9b98` |
| `scripts/research_abmg/m1w1/prepare_real_inputs.py` | 9,456 | `812cf4875dd31774ce6941932bb3b9e8a52b385c73d088f72b23423177357b15` |
| `scripts/research_abmg/m1w1/resume_real_experiment.py` | 22,970 | `6e5723b333c10bfcd982e03505a2d3ebbe24b9c631ec3505bef01e7e36f312f7` |
| `scripts/research_abmg/m1w1/run_real_experiment.py` | 53,486 | `fba40e003d7f5cbc1ad0e75086878908a4e17571be57562ece7ae87cb9db538d` |
| `scripts/research_abmg/m1w1/source_guard.py` | 2,442 | `7a31451998010155701ce538190bbb97bd897cc002c1a03bc3dd8c9d079b824d` |
| `scripts/research_abmg/m1w1/runner.py` | 16,296 | `0fc22baed165abde2dab1e50468d9c1a82e720b9146aea8030ca4852aab4dc04` |
| `scripts/research_abmg/m1w1/synthetic_fixture.py` | 9,435 | `b40bc92f545a57e3b45bdf734c54d313e1aad5c448119f4dda2ffb44d25159d1` |
| `scripts/research_abmg/m1w1/tests/test_m1w1.py` | 15,425 | `b895dabd588c26ff75e6092a4494150bd93ec602c6cac5e91386018a84d5dc8a` |

## Method and reproducibility limits

- B0 is the binary Gaussian signed C1 baseline. B1 applies positive Mask-overlap admission to queried-defect feedback. B2 adds the Type-aware nearest same-sign merge refusal described in the R1 report.
- Product results are preliminary and cover two products only; no confidence intervals or independent repeat are recorded.
- R1 used the torch environment, DINOv2 ViT-L/14 Reg4 and the prior-paper source commit recorded in `BASELINE_PROVENANCE.md`. It did not use the dinov3 environment.
- R1's run manifest lacks complete argv and the runtime workspace code hash. The current adapter file hashes above do not establish byte identity with the executed adapter.
- The current adapter depends on six vendor modules from the prior-paper source. Those vendor files are not uploaded here; this archive supports research/source review but does not guarantee an independently runnable clone.
- Event tapes, image and Mask identities, unqueried labels, per-view label files, C64 identities, seals and private feedback receipts remain local-only.
- No source files from the prior-paper vendor tree, historical `source_pins.json`, cross-route P0 readiness audit, ignored output, or unrelated worktree file is included.

The SHA-256 of this index is intentionally not embedded in itself; its content is bound by the archive commit.
