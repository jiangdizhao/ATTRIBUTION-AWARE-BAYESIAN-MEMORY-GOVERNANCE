# Frozen Attribute Scorer

## Feature construction

The visual encoder is frozen DINOv2 ViT-L/14 Reg4. The implementation reuses the E2-A1 canonical image preprocessing and emits the final `x_norm_patchtokens`: 1024 tokens of 1024 dimensions on a 32 by 32 patch grid. Each token is independently L2-normalized. The 32 by 32 valid-patch mask is defined from patch centers inside the letterboxed image content; it gates pooling but cannot undo padding-token influence inside transformer attention.

The annotator marks a point in each side independently. The point maps from its source-image pixel center into the 448 by 448 canonical coordinates. Among fully valid 3 by 3 windows containing its patch, the selected target window minimizes squared distance from the point to the window center, with row-major tie-breaking. A clipped 5 by 5 neighborhood minus that target, intersected with valid patches, is the context ring. The paired relation vector is:

```text
r = unit(mean(valid patch tokens in target R))
c = unit(mean(valid patch tokens in context C))
z = r - c
```

Invalid point patches, no fully valid target, empty context, or nonfinite/zero pooled features invalidate that side; the pair is skipped rather than assigned a guessed constraint.

## Pairwise objective

For displayed left/right vectors, define `d = z_left - z_right`. The comparison maps to `q=+1` for `left_stronger`, `q=-1` for `right_stronger`, and `q=0` for `similar`. The only learner is a zero-initialized, no-intercept, unit-weight Ridge regressor:

```text
w* = argmin_w sum_i (q_i - w^T d_i)^2 + lambda * ||w||_2^2
lambda = 1
```

For row matrix `D`, the implementation uses the float64 dual solution
`w = D^T solve(D D^T + lambda I, q)` with a stable linear solver and no explicit inverse. Scores are `a_left=w^T z_left`, `a_right=w^T z_right`, and `delta=a_left-a_right`.

No intercept, class/product ID, source defect type, single-image label, confidence, point role, natural-language note, filename, held-out target or hidden fixture value enters the scorer. An accepted `q=0` event remains a zero-target constraint.

## Online order

For each pair, restore the model state from before the event; compute and write-once seal scores, input/state hashes and region validity; then reveal the comparison; then apply the eligible update and store a new immutable state. Future synthetic pairs are sealed before held-out truth is passed to the independent evaluator. A fresh interpreter reloads the resulting state before re-scoring them.

These equations describe the tested implementation. Because the frozen contract's math markup is malformed, this file is not presented as a replacement pre-registration; see [the erratum](CONTRACT_NOTATION_ERRATUM.md).
