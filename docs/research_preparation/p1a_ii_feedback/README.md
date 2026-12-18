# A-II-0 Synthetic Attribute Feedback Loop

This archive records a synthetic-only implementation and UI acceptance exercise. It does not establish that DINOv2 features measure abrasion or that sparse pairwise feedback transfers to industrial products.

## Read in this order

1. [Frozen implementation contract](A_II_0_IMPLEMENTATION_CONTRACT.md) — frozen before synthetic evaluation; its original bytes and SHA-256 are preserved.
2. [Contract notation erratum](CONTRACT_NOTATION_ERRATUM.md) — documents formula-rendering defects discovered during post-run review without rewriting the frozen contract.
3. [Acceptance report](A_II_0_ACCEPTANCE_REPORT.md) — scope, actual results, status gates, and limitations.
4. [Feedback schema](FEEDBACK_SCHEMA.md) and [attribute scorer](ATTRIBUTE_SCORER.md) — implementation record for the two-step input and update path.
5. [Windows GUI validation](GUI_VALIDATION.md) — actual Tk window, controls, interaction, persistence and screenshot status.
6. [Real pilot design note](REAL_PILOT_DESIGN.md) — a proposal only; no real queue or annotation was created.

The safe aggregate is in [SYNTHETIC_TEST_SUMMARY.json](SYNTHETIC_TEST_SUMMARY.json). Code is under `scripts/research_d6/p1a_ii_feedback/`. Generated images, features, coordinates, synthetic truth, model states, prediction seals, evaluator rows and the GUI screenshot stay in the ignored local `outputs/research_d6/p1a_ii_feedback/` tree.

## Scope boundary

Only procedural synthetic textures were generated. No real image, real annotation, protected sample, defect label, mask, D-conf asset or existing human-label file was opened. The frozen DINOv2 backbone was used for inference on the generated images; the backbone was not trained. A real pilot is not authorized by this archive.
