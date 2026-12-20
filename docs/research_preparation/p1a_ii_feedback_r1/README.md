# A-II-0-R1 — synthetic feedback repair archive

This folder records the versioned synthetic-only acceptance repair for A-II-0. It does not report a real-image experiment or authorize real annotation.

## Reading order

1. [Acceptance report](A_II_0_R1_ACCEPTANCE_REPORT.md) — decision, scope and limitations.
2. [Implementation contract](A_II_0_R1_IMPLEMENTATION_CONTRACT.md) — frozen R1 contract.
3. [Contract validation](CONTRACT_VALIDATION.md) — hashes, notation and input freeze.
4. [Pair-08 review](PAIR_08_TRUTH_REVIEW.md) — sealed visual review before score access, then separate post-seal audit.
5. [Event isolation](EVENT_ISOLATION_VALIDATION.md) — one-event reveal, replay and recovery tests.
6. [Controlled response](CONTROLLED_VISUAL_RESPONSE.md) — two fixed P/D synthetic pairs.
7. [Safe aggregate](SAFE_AGGREGATE_RESULTS.json) — machine-readable summary without images, features or per-event answer files.

The archived code is under `scripts/research_d6/p1a_ii_feedback/` with the `r1_` prefix and `test_r1_event_protocol.py`. The R0 synthetic source run, its answer material, cached features, model state, per-event receipts and all R1 outputs remain local-only under Git-ignored `outputs/` directories.

## State

- R0 remains unchanged: the registered held-out directional result is 0/2.
- Pair-08 review is `CONTRADICTED`; the review was not blind to the previously known 0/2 aggregate.
- The corrected R1 event-loop replay reproduced four accepted updates and two skips and reached the exact persisted R0 state digest.
- Both newly fixed synthetic P/D controls produced the predeclared positive readout response. This supports only those two synthetic interventions.
- No real images, real labels, protected data, or new annotations were accessed.
