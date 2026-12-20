# Event-isolated feedback validation

## Final path

The accepted event-loop replay is local-only at `outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01/eventloop_v2/`. A first private smoke pass exposed that the gateway response included confidence, contrary to the frozen R1 contract. That pass is retained locally but superseded. The final gateway returns only the current event's comparison; confidence and free-text remain outside the learner response. The final replay is the `eventloop_v2` run.

## Separation and ordering

`r1_prepare_answers.py` is a distinct trusted preparation process. It reads the local R0 synthetic truth and writes six one-event answer files for development events plus a separate two-pair evaluator-only file. The learner does not import this preparation module and does not read the source truth file.

`r1_answer_gateway.py` runs as a separate process for each RPC. `Reveal(event_id, prediction_seal)` verifies the exact event, prediction-file SHA, pair and revision, then returns only that event's comparison. A persisted pending reveal is idempotent until acknowledged. The gateway rejects absent or wrong seals, unknown events and out-of-order events. It will not return a held-out answer, another event's answer, single-image label, confidence or note. Acknowledgement requires a matching committed receipt and state digest.

`r1_replay.py` uses cached R0 pair features and visible event fields. For each event it seals prediction first, requests that event's answer, validates whether it is update-eligible, then persists the update. A repeat uses the same logical event ID and cannot be observed twice. Held-out predictions are sealed only after the six development events; evaluator truth is read by `r1_evaluate_heldout.py` afterward.

## Replay result

The six registered development candidates produced four accepted updates (two `q=+1`, one `q=-1`, one `q=0`) and two legal skips (one unjudgeable, one missing confirmed reference visibility). The final R1 state digest is `60d3a07ac5f28dabff00429a3aa0ed89b52e1c68bdbae32ed64ae3c9d45a3c5c`, exactly matching the preserved R0 state. Its immutable state-file SHA is `971b59ac13df1d36f811d1691b8efc05c4bfa4e7da932e8c362c5347fa878d80`. The R1 held-out prediction seal SHA is `48c53dcac1da39aaa906dfd7ab7bb8f76723774a7738ff0354a21ddb5770aa71`; both R1 pair scores match preserved R0 scores within `1e-8`.

## Regression checks

The synthetic-only R1 test module passed:

- Contract hash, old R0 contract hash, zero illegal control bytes, balanced math fences, and pre-score input seal.
- No full-truth or evaluator-only path in the learner/gateway source.
- Unsealed request, wrong seal, wrong event and out-of-order request rejection.
- Only-current-answer payload and idempotent pending reveal; duplicate after acknowledgement returns no answer.
- Future-answer permutation and single-label/note perturbation leave the first prediction SHA and state digest unchanged.
- Left/right antisymmetry; `q=0` acceptance; invalid-region and unjudgeable skips; duplicate logical update rejection.
- Recovery after prediction seal, after reveal, and after immutable state write but before pointer commit. Every resumed final prediction seal and state digest matches uninterrupted R1.

The private test summary SHA is `d80251bcadd2e781768161499a10dafe0d501362bcaff385f00a8cd52935feef`.

No GUI source was changed. The existing R0 Windows GUI render/save-reload check remains historical evidence; R1's new gateway has not been wired into a user-facing annotation window or separately GUI-tested. Any real annotation preparation should include that integration and a Windows GUI regression first.
