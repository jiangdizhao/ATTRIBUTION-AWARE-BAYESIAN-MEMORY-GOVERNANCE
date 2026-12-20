# A-II-0-R1 Implementation Contract

**Version:** 1.0  
**Frozen:** 2026-12-20 (Australia/Sydney), before R1 controlled-response scoring and before any R0 prediction/weight is opened for pair-08 review  
**Base:** `0347e6937c77d125b67978e08e500e48b3f2a28b`  
**R0 contract SHA-256:** `0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592`  
**Scope:** synthetic software-repair and two-pair frozen-readout diagnostic only.

This version repairs the formula serialization defect in the R0 contract and adds two diagnostics requested in R1: an ordered, isolated feedback reveal; a review of the existing pair-08 synthetic comparison truth; and exactly two matched P/D visual interventions. R0 files, R0 results, R0 labels, seals and outputs are immutable. Nothing here is a new real-data experiment or a real annotation authorization.

## 1. Frozen identities, runtime and outputs

- New run ID: `run_20261220_01`.
- R1 code is additive under `scripts/research_d6/p1a_ii_feedback/`; existing R0 modules are not edited.
- Private inputs/outputs are under `outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01/` and must remain Git-ignored.
- Use the already installed Windows `torch` environment and the local frozen DINOv2 ViT-L/14 Reg4 checkpoint. The R0 checkpoint SHA-256 is `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`; no download or installation is allowed.
- No network model loading, real image, real label, real Point, D-conf, protected fold, or other research output is an input.

## 2. Input and versioned record contract

R1 extends the R0 synthetic item and pair records without changing their meaning. All R1 records use explicit versioned schema names. A visible item contains only the image, a synthetic opaque presentation ID, object-group ID for local bookkeeping, dimensions, image SHA, current legal Point and current per-side reference-texture visibility. The learning process receives no defect-state field, fixture-strength field, source cue name, label, note, confidence, filename or future role answer.

The pair event has a unique `logical_event_id` and a presentation revision. Repeated presentations map to the same logical event identity; a repeat is an agreement check and cannot add a second Ridge row. Pair inputs are sealed separately from comparison feedback. Prediction seals contain the two continuous scores, their difference, feature/input hashes, region validity, the exact prior model-state digest and event/revision identity, but no comparison value or `q`.

## 3. Pixel, Point, region and feature definitions

After EXIF transpose, an integer source pixel index `(i_x,i_y)` denotes its center. For source width `W` and height `H`:

$$
u = \frac{i_x+0.5}{W}, \qquad v = \frac{i_y+0.5}{H}.
$$

For a centered letterbox with top/left offsets `(t,l)` and resized content dimensions `(H_r,W_r)`, map to canonical 448 by 448 coordinates:

$$
x_c = l + uW_r, \qquad y_c = t + vH_r,
\qquad (r_p,c_p)=\left(\left\lfloor\frac{y_c}{14}\right\rfloor,\left\lfloor\frac{x_c}{14}\right\rfloor\right).
$$

**Equivalent plain text:** divide `y_c` and `x_c` by 14 and floor to obtain patch row and column; `x_c` and `y_c` are the pixel-center normalized coordinates mapped into the resized content rectangle.

The R0 E2-A1 preprocessing is unchanged: EXIF transpose, RGB, aspect-preserving resize into 448 by 448 with nearest-positive-integer rounding and exact halves upward, Pillow 9.3.0 single-pass BILINEAR, centered padding (odd remainder on right/bottom), float32 `[0,1]`, ImageNet mean/std, then zero padding after normalization. The valid mask marks 14 by 14 patch centers inside the resized-content rectangle. It gates pooling; it does not undo padding influence in DINO attention.

Use only final-layer `x_norm_patchtokens` from frozen DINOv2 ViT-L/14 Reg4: 1024 tokens by 1024 dimensions. Exclude CLS and register tokens. Independently L2-normalize each token in float32, as R0 did.

The target `R` is a fully valid 3 by 3 window containing the Point's patch. Choose the one whose center has minimum squared Euclidean distance to `(x_c,y_c)`; ties use row-major `(row_start,column_start)`. The context `C` is the clipped 5 by 5 window around that 3 by 3 target, with the target removed, intersected with the valid mask. An invalid Point patch, absent full target, empty context or zero/nonfinite pooled vector makes that view invalid; it is not imputed.

For valid patch tokens `T_p`:

$$
\bar T_R=\operatorname{mean}_{p\in R}T_p,\quad
r=\frac{\bar T_R}{\|\bar T_R\|_2},\qquad
\bar T_C=\operatorname{mean}_{p\in C}T_p,\quad
c=\frac{\bar T_C}{\|\bar T_C\|_2},\qquad z=r-c.
$$

**Equivalent plain text:** average normalized tokens in the valid target and context separately; normalize each average to unit length; subtract context from target. No new representation, layer, window, ring or feature search is permitted.

## 4. Fixed Pairwise Ridge and readout

For left/right relation vectors, `d_i = z_left - z_right`. The target mapping is `q=+1` for `left_stronger`, `q=-1` for `right_stronger`, and `q=0` for `similar`. `unjudgeable` has no numeric target. Both reference textures must be `yes`, both relation vectors valid, and the event judgeable before update.

$$
w^\star=\arg\min_w\sum_{i=1}^{n}(q_i-w^\top d_i)^2+\lambda\|w\|_2^2,
\qquad \lambda=1, \quad w_0=0.
$$

For rows of `D`, the equivalent dual solution is:

$$
w=D^\top\operatorname{solve}(DD^\top+\lambda I,q).
$$

**Equivalent plain text:** no intercept; unit event weights; minimize squared `q - w dot d` residual plus `lambda` times squared L2 norm; use a float64 linear solve, not an explicit inverse. Prediction is `a(z)=w dot z`, with `a_left`, `a_right` and `delta=a_left-a_right`.

The four accepted R0 events form the existing initial state. Load the R0 persisted state if its receipt, hashes and weights match; otherwise reconstruct only those four accepted rows from the corresponding frozen R0 features and compare state and historical sealed scores. Do not use any R1 diagnostic pair to update, tune or select the scorer.

## 5. Ordered feedback reveal and persistence

The R0 demo's full truth file must not enter the prediction/learner process. R1's run preparation may read the synthetic truth in a separate preparation/evaluator step and write each development comparison to its own answer-only file; held-out comparison answers are stored separately and are inaccessible to the learning runner.

The learner uses the interface `Reveal(event_id, prediction_seal)`. It runs through a separate answer-gateway process that reads only the requested event's answer file. It returns only that event's comparison value and receipt. It rejects a missing or invalid seal, wrong event ID, wrong revision, duplicate logical consumption, and out-of-order request. It must never return another event's answer, a held-out answer, single-image state, confidence or note. The learner process must not open `synthetic_truth_local.json` or the held-out truth store.

Required event phases are `PREDICTION_SEALED -> FEEDBACK_REVEALED -> STATE_COMMITTED`. The answer receipt and immutable model state are write-once. On restart, replay the legal current event from the last committed state; identical event/revision and seal are idempotent. A state event ID cannot be consumed twice. A higher correction revision carries a reason and source revision and replaces the same logical event; it is never a second training row. Held-out labels are read only by a separate evaluator after the complete held-out prediction seal exists.

## 6. Pair-08 truth review (before reading its prediction)

Review the original source images and reconstructed canonical model inputs, source generator operations, left/right swap, Point mapping, selected `R`, side identities, reference visibility and registered comparison. Do not open the old pair-08 prediction score/direction or scorer weights until an independent truth-review record has been written once and hashed. Record one of `CONFIRMED`, `CONTRADICTED`, `AMBIGUOUS`, `NOT_VERIFIABLE`. Because the prior 0/2 result is already known from the research conversation, this is not an independent blind audit. Preserve the original 0/2 and label; if contradicted, add a versioned descriptive re-score only after the truth seal, without training or changing any old files.

The registered source definitions under review are `syn-015: similar_b, strength 0.47` and `syn-016: parallel_fine, strength 0.02`. The raw pair is `syn-015` versus `syn-016`, `right_stronger`; actual displayed order may be swapped by the fixed seeded left/right randomization. Reconcile any answer against the displayed item identities rather than assuming source order.

## 7. Two and only two controlled visual interventions

Use exactly two fixed synthetic backgrounds (A/B) with distinct predeclared seeds, and exactly four new images: preserved texture `P` and disrupted texture `D` on each background. Background A seed is 4101; Background B seed is 4102. Both are 448 by 448 RGB images. Create base color `[206,205,201]`, add the same deterministic Gaussian noise field (standard deviation 2.0) within each P/D pair, and draw horizontal dark stripes from `y=8` every 18 pixels with color `[115,119,119]` and width 3, followed by a one-pixel highlight at `y+3` in `[232,231,226]`. The two background seeds create different noise fields while retaining this fixed direction/spacing. Draw the same outer trace contour (ellipse centered at `(224,224)`, 72 by 26 pixels, one-pixel outline) in both versions. Within each pair, keep every base/noise/outer-contour pixel equal. Only inside the fixed central ellipse mask with bounding box `[214,214,234,234)` does `P` retain the stripe component and `D` omit the stripe component while retaining the identical base and noise. No other image pair or seed is generated for response evaluation.

The central intervention mask is a fixed ellipse with bounding box `[214,214,234,234)` in canonical/source pixels; the shared outer trace footprint and all surrounding pixels are identical. The Point is the center source pixel `(223,223)` for all four images. The actual selected 3 by 3 `R` must contain the full intervention mask. Both sides have visible horizontal reference segments above and below the fixed trace, in bands `[170,196)` and `[252,278)`. This synthetic intervention is a pixel-level test of texture retention, not a physical abrasion simulation.

Before reading any scores, verify (a) exact pixel equality outside the mask for each P/D pair, (b) P's central vertical finite-difference texture energy exceeds D's by at least 5.0 grayscale units, (c) the mask lies fully inside the actual target `R`, (d) mean absolute per-channel difference between canonical normalized model-input tensors within the mask is at least 0.02, and (e) both reference flanks remain visible in both P and D. Define grayscale as `Y=0.299R+0.587G+0.114B`; define central energy as the mean absolute `Y(x,y+1)-Y(x,y)` over adjacent pixel pairs fully inside the mask. The mask/energy checks are evaluator-only and never enter the scorer.

Freeze the numerical response zero tolerance at `epsilon_delta=1e-8`. For each background record `a_D`, `a_P`, `delta_a=a_D-a_P`, `||r_D-r_P||_2`, `||c_D-c_P||_2`, and `||z_D-z_P||_2`. A background has the predeclared expected response only if `delta_a > 1e-8`. Both comparisons are held out: they never update or tune `w`. Do not search layers, regions, lambda, thresholds, image seeds or replacement samples. Two controlled pairs have no inferential statistical power.

## 8. Frozen acceptance criteria

**Engineering gates:**

1. R1 contract contains no forbidden control characters (only LF/CRLF and TAB permitted), formulas render as intended, and plain-text equations agree with code.
2. R0 contract SHA, R0 outputs, original label, original 0/2 and original seals remain unchanged.
3. Pair-08 review is sealed before its old prediction or scorer weights are opened.
4. No prediction process imports/loads a whole truth file; `Reveal` requires a valid same-event seal and legal stream order.
5. Wrong seal/event, out-of-order reveal and duplicate logical event are rejected; left/right swap with reversed q is mathematically equivalent; legal `q=0` updates; invalid visibility and unjudgeable feedback skip.
6. Future-answer permutation cannot alter any prior sealed prediction or learner state.
7. Crash/restart at each phase (after seal, after reveal receipt, during state-pointer commit) produces the same committed state as uninterrupted execution, with no duplicate event update.
8. Blind repeat presentation has no new logical supervision weight.
9. Persisted scorer reload matches its saved digest and historical R0 scores within absolute tolerance `1e-8`.
10. The two controlled input pairs pass the predeclared pixel, visibility and region checks; all response values are retained, including negative or inconsistent responses.

Engineering status is one of `ENGINEERING_PASS`, `ENGINEERING_FAIL`, or `ENGINEERING_UNVERIFIED`. Visual diagnostic status is selected only from the categories in the R1 task brief; it is not an engineering status. Stop before real annotation regardless of outcome.

