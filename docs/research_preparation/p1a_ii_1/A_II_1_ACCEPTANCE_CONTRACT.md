# A-II-1 Acceptance Contract

**Version:** 1.0<br>
**Frozen:** 2026-12-20, before A-II-1 GUI integration acceptance<br>
**Baseline:** `3043383ccb5e7d9a85ea8fb8d1d33fa27487947b`<br>
**Scope:** Windows GUI to R1 event-gateway integration, synthetic inputs only.

## 1. Scope and immutable inputs

This contract tests whether the existing two-image Tk interface can seal the actual current Point/visibility input before a human comparison, and route that comparison through the R1 event-isolation gateway into the fixed Pairwise Ridge. It is software-path evidence only. It does not test real attribute validity, transfer, or model performance.

Use only the existing local R0 synthetic fixture and its 16 cached DINOv2 feature bundles: 12 development items, 6 development pairs, and the two already registered held-out pairs are not opened for scoring or feedback. No synthetic truth file is opened by the GUI, gateway, learner, or validation harness. Existing cached tokens and valid-patch masks are read-only inputs. No model is loaded, no feature is extracted, and no new image is generated.

The A-II-1 acceptance run is a new Git-ignored directory with an empty Ridge state. Its six GUI event identities are newly assigned opaque logical IDs; no R0 logical event ID or consumed R0 training row is imported. One additional blinded repeat presentation is used only for repeat-protection checks and never enters the gateway or Ridge.

## 2. Event and revision identity

- `logical_event_id` is stable across an explicitly voided, not-yet-submitted seal and its replacement revision.
- `revision` starts at 0 and increases only after a recorded explicit void. The event-gateway `event_id` is `logical_event_id + "_r" + two_digit_revision`.
- The model may contain a logical event at most once. A voided revision never receives an answer file, never reaches `Reveal`, and cannot be submitted after the active schedule advances to the replacement revision.
- Repeated presentations have a separate presentation ID and `presentation_kind=REPEAT`. They may be sealed and recorded for agreement checking, but do not call the gateway or update Ridge.

The first-to-last event schedule is ordered and write-once except for an explicit current-event void before any answer submission. A void preserves the old event schedule snapshot, prediction seal, input, feature file, reason, source revision, timestamp, and SHA; then an atomic active-schedule replacement registers the higher revision at the same queue position. The gateway rejects old revisions and out-of-order events.

## 3. Frozen visual input and scoring

The GUI must use the current image, current displayed left/right identity, current source-pixel Point, and current reference-texture visibility. Point coordinates are EXIF-corrected source-pixel integer indices. The frozen mapping is the existing A-II-0-R1 mapping: 448-by-448 letterbox, 32-by-32 grid, patch size 14, valid-patch mask, closest fully valid 3-by-3 target window containing the Point, clipped 5-by-5 neighborhood minus the target as context, and the existing row-major tie-break.

For normalized cached patch tokens, independently pool and unit-normalize `r=mean(T_R)` and `c=mean(T_C)`, then `z=r-c`. The pair input to Ridge is `d=z_left-z_right`. Pairwise Ridge stays lambda 1, float64, no intercept, unit event weight. `left_stronger=+1`, `right_stronger=-1`, `similar=0`; `unjudgeable` has no numeric target. Both visibility values must be `yes`, and both regions must be valid, for a numeric update. Confidence, notes, single-image labels, filenames, generator metadata, and future answers are not learner inputs.

## 4. Legal sequence and state transitions

1. Display the current synthetic pair with generic A/B labels.
2. Set current A/B Points and visibility in the GUI.
3. Compute relation vectors from the current Points and cached tokens.
4. Seal pair input, feature bundle, and pre-feedback prediction/state digest immutably.
5. Lock Point and visibility controls; enable comparison only after seal success.
6. On explicit user submission, save only the current comparison to this event's answer file.
7. Call the R1 gateway in a separate Python process with event ID and prediction-seal SHA.
8. Accept only that event's comparison from the gateway. Verify seal, feature hash, input, schedule order, and pre-update state.
9. Apply exactly one Ridge update for a valid numeric event, or record a legal skip. Persist state and commit receipt.
10. Acknowledge the exact commit receipt to the gateway. Only after acknowledgement may the interface advance.

Before feedback submission, a sealed event may be invalidated only by an explicit void action with a non-empty reason. After answer submission, reveal, or state commit, Point/visibility edits and ordinary revision are forbidden. Zoom, pan, and original-size viewing remain available after sealing and cannot mutate the sealed input.

If the app closes after a seal, it restores the event, displayed A/B order, Point, visibility, revision, seal and lock state. If an answer exists, that answer is immutable and the saved submission draft can be resumed. If a commit receipt exists but acknowledgement is incomplete, recovery verifies and acknowledges that receipt without applying another update. An acknowledged event cannot be learned twice.

## 5. Numerical and integrity acceptance

- Pixel/index identities, item SHA, event, revision, left/right mapping, Point coordinates, region-index sets, and logical-event IDs: exact match.
- Independent reference versus GUI `r`, `c`, `z`, and `d` computations on float32 cached tokens: maximum absolute error at most `2e-7`; relative error is reported and bounded by `1e-6` where the reference magnitude is nonzero.
- Serialized prediction feature arrays versus the GUI-produced arrays: exact SHA-bound readback; comparison to independent reference uses the same absolute/relative tolerances above.
- Ridge stored `D` row versus the feature bundle's `z_left-z_right`: maximum absolute error at most `2e-7`. Ridge state digest and reload must match exactly; float64 scores after reload must match within absolute `1e-10`, zero relative tolerance.
- Materially different Point regions are proven by exact different `R`/`C` index sets and independent recomputation. A scalar score need not change.
- Stale feature reuse after Point change, post-seal feature tampering, old-revision submission, duplicate logical update, and out-of-order reveal must be rejected without changing learner state.

## 6. Frozen Windows acceptance actions

Use the actual Windows Tk window and the installed interpreter `D:\anaconda3\envs\torch\python.exe`; use Tk event injection or equivalent desktop automation against rendered controls. Save screenshots and per-event traces only in the ignored local run directory.

Check: two rendered images; original-size controls; independent zoom/pan; Point mapping after viewport changes; P1 same-region movement with changed source coordinates; P2 movement into one predeclared distinct valid region; feedback disabled before seal; Point/visibility locked after seal; explicit void and reseal; ordinary current-input submission; duplicate/old-revision protection; restart after seal and after commit-before-ack; blinded repeat with no inherited answer and no second update; and key controls visible at the default and minimum supported window sizes.

## 7. Decision rules and limits

- `READY_FOR_OWNER_REVIEW`: all integrity, independent Point-to-Ridge, gateway, persistence, feedback-semantics, and actual Windows-render/interactions checks pass.
- `ENGINEERING_FAIL`: a reproducible wrong coordinate/identity, stale feature use, pre-seal feedback path, gateway bypass, repeated update, or incorrect persistence is found. Repair only the A-II-1 implementation and repeat the affected checks.
- `INSUFFICIENT_VERIFICATION`: required cached input, Windows rendering/interaction, or an independent path cannot be verified. Unit tests cannot substitute for actual GUI operation.

No result authorizes real-image access, a real annotation queue, or A-II-2. Synthetic comparison outcomes are not an acceptance criterion.
