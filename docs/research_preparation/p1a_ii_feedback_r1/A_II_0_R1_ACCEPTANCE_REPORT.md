# A-II-0-R1 acceptance report

**Scope:** versioned, synthetic-only feedback isolation repair and two fixed visual-response controls. No real-image experiment was run.

## Decision

- **Engineering:** `ENGINEERING_PASS` for the R1 headless synthetic event and readout path.
- **Visual diagnostic:** `VISUAL_RESPONSE_SUPPORTED_ON_SYNTHETIC_CONTROLS`.
- **Real-data status:** not assessed; no real annotation or real-image access was authorized or performed.

## Evidence

1. The new R1 contract was frozen at SHA-256 `b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a`. R0's contract and all its run files were left unchanged.
2. Pair-08 was visually reviewed and sealed before opening its stored score/weights. The displayed registered direction was contradicted by visible texture disruption. The original R0 result remains 0/2; a descriptive recount after this review is 1/2, without retraining.
3. The corrected isolated event loop consumed six development candidates: four updates and two legal skips. It reproduced the exact R0 persistent state digest and held-out scores. The learner/gateway source does not access the full truth or evaluator-only store.
4. Wrong/missing seals, wrong/out-of-order events, duplicate logical use and crash points were tested. Resume after each crash point matched uninterrupted prediction and state hashes.
5. Exactly four newly generated P/D images passed the pre-score visibility and geometry checks. The frozen readout produced positive `Δa` for both backgrounds (+0.0373675290 and +0.0272282131).

## Provenance and limits

The exact R0 as-run bytes for all five recorded Python modules are absent from the current source tree: every recorded module SHA differs from the present tracked file SHA. The R1 replay matches persisted R0 state and score artifacts, but cannot certify byte-for-byte reconstruction of the original complete source. No history was rewritten.

The controlled-response output also does not contain the exact scoring-runner source SHA. After the score run, only the local R0 path was moved from an embedded default to a required CLI argument; the scoring logic did not change. This exact-byte R1 invocation detail is not recoverable from the saved output and is reported as unknown.

The first private R1 smoke replay exposed confidence in the gateway response. That contradicted the frozen contract. The gateway was corrected, and the final accepted event replay was run in the separate local `eventloop_v2` subdirectory. The first private output was retained, not used for final acceptance. The controlled readout state is identical to the final v2 replay state.

R1 did not modify or GUI-integrate the existing annotator. Its headless event path passed; user-facing integration remains unverified. Historical Windows GUI evidence applies to the unchanged R0 GUI only.

The pair-08 decision is a single-reviewer judgment on a synthetic texture definition, not physical abrasion truth. The two controlled backgrounds are fixed examples, not independent statistical evidence. Neither result supports claims of real-world recognition, transfer, broad concept validity or model superiority.

## Next-step recommendation

It is reasonable to prepare a separately authorized pilot of 6–8 real comparison pairs, but **do not start that annotation from this result alone**. Before any real queue or image access, wire the event gateway into the existing GUI and run a focused Windows test for seal-before-reveal, saved/reopened progress, blind-repeat identity and no second update. Then request a separate bounded real-pilot authorization. No such work was started here.

## Windows commands

Set `$R0` to the local-only R0 synthetic run path and `$V2` to `outputs\research_d6\p1a_ii_feedback_r1\run_20261220_01\eventloop_v2`. The final event replay is deterministic and idempotent:

```powershell
$R0 = '<local-only R0 run directory>'
$V2 = 'outputs\research_d6\p1a_ii_feedback_r1\run_20261220_01\eventloop_v2'
& 'D:\anaconda3\envs\torch\python.exe' scripts\research_d6\p1a_ii_feedback\r1_prepare_answers.py --source-run $R0 --run-dir $V2
& 'D:\anaconda3\envs\torch\python.exe' scripts\research_d6\p1a_ii_feedback\r1_replay.py --source-run $R0 --run-dir $V2
```

The separate R1 gateway test requires `LP_AII0_R0_RUN` and `LP_AII_R1_EVENT_RUN` to point to local-only paths. Controlled-response scoring is not part of the replay command and must not be repeated as a real-data test.
