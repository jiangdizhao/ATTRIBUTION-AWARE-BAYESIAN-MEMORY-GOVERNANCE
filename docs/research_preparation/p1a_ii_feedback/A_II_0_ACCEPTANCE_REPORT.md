# A-II-0 Synthetic Attribute Feedback Loop — Acceptance Report

**Date:** 2026-12-18
**Scope:** synthetic-only software and feature integration check. No real study data or labels were accessed.

## Gate result

| Gate | Status | Evidence |
|---|---|---|
| `DATA_AND_UI_CONTRACT` | `UNVERIFIED` | The contract was frozen before evaluation and its recorded SHA matches, but post-run inspection found malformed serialized math in the point/region and Ridge equations. The file was preserved unchanged; see the notation erratum. |
| `SYNTHETIC_LEARNING_LOOP` | `PASS` | Four valid synthetic comparison events updated the fixed learner; two events were skipped under the registered visibility/judgment rules. The exploratory held-out directional result was 0/2, so this is evidence that the software loop executes, not evidence of useful visual generalization. |
| `FROZEN_FEATURE_INTEGRATION` | `PASS` | The frozen local DINOv2 ViT-L/14 Reg4 checkpoint produced finite normalized patch-token features for all 16 generated images; feature shape was 1024 by 1024 with a 32 by 32 valid-patch mask. |
| `WINDOWS_RENDER_VALIDATION` | `PASS` | A real Windows Tk window displayed two generated images. Independent side zoom/pan and point mapping, blind-repeat answer hiding, save/restore, and the label-free-before-seal ordering were checked. A local-only screenshot was captured and visually inspected. |
| `PERSISTENCE_AND_RELOAD` | `PASS` | A fresh Python process reloaded the saved learner. Both held-out pair scores matched the sealed values with maximum absolute difference 0.0; the prediction file SHA and model-state digest were unchanged. |

**Overall:** `INSUFFICIENT_VERIFICATION`. The implementation path is exercised, but the frozen contract's formula serialization defect prevents a clean all-gates-ready declaration. The synthetic ranking result is also negative and too small to support a scientific claim. No real pilot is authorized or started.

## Frozen inputs and runtime

- Contract SHA-256: `0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592` (verified after evaluation; the contract file was not changed).
- Python: `D:\anaconda3\envs\torch\python.exe`, Python 3.11.14; PyTorch 2.0.1+cu117 and torchvision 0.15.2+cu117.
- Frozen model: DINOv2 ViT-L/14 Reg4; checkpoint SHA-256 `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`; local hub source tree SHA-256 `7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`.
- Device: RTX 3090 Ti (`cuda:0`), float32 inference; two PyTorch CPU threads. Backbone parameters had gradients disabled. The optional xFormers extension was unavailable, so the installed upstream implementation used its vanilla attention/SwiGLU fallback; no packages were installed.
- The frozen DINOv2 model ran only on 16 deterministic procedural images. No network fetch or checkpoint download occurred.

The feature/scorer acceptance run used the core code recorded in the local ignored `run_configuration.json`. A later GUI-only layout adjustment moved the revision button to a separate row; the final GUI validation was run after that change. The mathematical scorer, feature extraction and feedback state code were not changed after the acceptance run.

## Synthetic fixture and outcomes

The fixed fixture contains 16 generated images in eight pair events: six development candidates and two held-out pairs separated by object-group membership. It includes regular parallel texture, multiple local disruption strengths, a normal structural seam, an aligned shallow line, a reference texture that is not observable, and a difficult close-strength comparison. These are procedural illustrations, not photographs or labeled industrial samples.

- Valid updates: 4 total — two `q=+1`, one `q=-1`, and one `q=0`.
- Skipped events: 2 — one because reference texture visibility was not confirmed, one unjudgeable. A skip was not converted to a tie or a negative label.
- Fixed conflict fixture: the synthetic single-image defect states pointed opposite to the separately saved comparison direction; the pair comparison supplied the consumed `q`. The single-image states were not passed to the learner.
- Held-out direction: 0 of 2 directional pairs ordered correctly. This is an exploratory synthetic result with only two held-out pairs; it provides no real-visual, product-transfer or efficacy evidence and was not used to tune the fixture or learner.
- Algebra/software tests: 16 of 16 passed. These test the fixed objective, sign behavior, `q=0`, skip behavior, metadata isolation, point/region geometry, seal-before-reveal order, persistence, reload and one-time event consumption.

The first acceptance invocation completed feature generation, the update loop, held-out sealing/evaluation and fresh-process reload, then encountered a post-run aggregation `KeyError` on an outdated summary field name. The aggregation key was corrected and `summarize_existing` generated the summary from the already sealed outputs; it did not rerun the learner or alter those outputs. The preserved output directory records both the result artifacts and the recovery. End-to-end shell time was approximately 17 seconds on the available GPU.

## Commands

From the repository root, the acceptance command was:

```powershell
& 'D:\anaconda3\envs\torch\python.exe' scripts\research_d6\p1a_ii_feedback\demo.py --acceptance --run-dir outputs\research_d6\p1a_ii_feedback\run_20261218_01
```

The deterministic regression command was:

```powershell
& 'D:\anaconda3\envs\torch\python.exe' scripts\research_d6\p1a_ii_feedback\test_synthetic.py
```

The local GUI test was run by `gui_validation.py` against the already generated feature cache. All run receipts, features, synthetic truth, predictions, model states, per-event records and screenshot remain local under ignored `outputs/research_d6/p1a_ii_feedback/` and are intentionally not included in Git.
