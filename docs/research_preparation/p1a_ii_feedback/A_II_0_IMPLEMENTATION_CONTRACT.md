# A-II-0 Implementation Contract

**Version:** 1.0  
**Frozen:** 2026-12-18 (Australia/Sydney), before synthetic outputs were evaluated  
**Reference commit:** 3cc649db49715d771a48696ee856a39a64ed881f  
**Scope:** synthetic implementation and software acceptance only; no real image, annotation, identity, or protected-set access.

## 1. Purpose and limits

This contract tests whether an explicit pairwise human comparison can be recorded, translated to the registered mathematical target, used to update a persistent attribute scorer, and recovered in a fresh process. The only modeled cue is **texture disruption**. It is not equivalent to abrasion, and this synthetic exercise does not establish real visual validity, industrial transfer, or the Direction A paper claim.

No natural-language explanation, single-image defect state, confidence, filename, source metadata, displayed-side identity, or held-out result may enter the scorer.

## 2. Synthetic-only input and split

The generator is deterministic (seed `20261218`) and creates procedural RGB textures directly; no real image, photograph, downloaded asset, or real image template is accepted. The fixed fixture contains:

- parallel regular machining-like texture;
- local transverse texture interruption at more than one strength;
- an intact structural seam that interrupts texture;
- a shallow line aligned with the regular texture;
- a flat/low-texture region whose reference texture is not observable;
- a close-strength pair for a deliberately difficult held-out ordering.

There are eight pair events (16 generated images). The first six pair events are development feedback candidates; the last two are held out by pair-connected object group and never update, fit, or select the learner. Each item has a synthetic-only object-group ID. No group may cross the development/held-out boundary. One development event is a fixed conflict case: left is a synthetic normal seam with single-image defect state `absent_assessable`, right is a synthetic shallow-scratch illustration with state `present`, while the seam has stronger local texture interruption; the registered comparison is `left_stronger`, hence (q=+1). These synthetic defect states are used only in a leakage negative control and never to derive q.

The comparison fixture is fixed in code before feature extraction. No image, label, threshold, feature, or parameter is selected or changed in response to held-out scores.

## 3. Single-image and pair records

Single-image records are independent from pair-comparison records. Single state is one of `present`, `absent_assessable`, `unobservable_or_uncertain`, `not_applicable`; confidence is `high|medium|low`; optional point includes `point_rolein{abrasion_candidate,confirmed_confusable_region,other,unknown}`; raw note, timing, presentation ID, item ID, object-group ID, and revision are retained. An Absent point means a confirmed confusable location only when explicitly assigned that role.

Pair input is sealed separately from comparison feedback. Pair fields include stable pair/item/group IDs, randomized left/right order, per-side point and reference-texture visibility (`yes|no|uncertain`), cue `texture_disruption`, comparison, confidence, raw Unicode explanation, presentation order, elapsed time, version and revision metadata. The pair panel never displays an existing single label, its confidence, point, or note. It never derives a comparison from a single label.

## 4. Pixel, canonical, patch and region contract

Displayed orientation is the EXIF-transposed orientation. A point is saved as an integer original-image pixel index ((i_x,i_y)) plus the pixel-center normalized coordinates
[
u=(i_x+0.5)/W,qquad v=(i_y+0.5)/H.
]
Save original dimensions, pixel and normalized coordinates, canonical transform, mapped patch row/column, and validity. GUI zoom/pan transforms are inverted to the original image before the pixel index is set; no repeated resampling is used for coordinates.

Feature preprocessing follows the existing E2-A1 DINOv2 contract: EXIF transpose, RGB, aspect-preserving resize into 448×448 using positive-rational nearest rounding with exact halves upward, Pillow 9.3.0 BILINEAR single-pass resize, centered padding (odd remainder to right/bottom), float32 RGB ([0,1]), ImageNet mean/std normalization, zero padding after normalization. The valid-patch mask contains 14×14 patch centers inside the resized content rectangle. This mask gates pooling; it does not undo padding-token influence during DINO attention.

The model is frozen DINOv2 ViT-L/14 Reg4, local source/checkpoint only, official final-layer `forward_features` output `x_norm_patchtokens` (1024 tokens × 1024 dimensions); CLS and four register tokens are excluded. Each patch token receives independent float32 L2 normalization as in the E2-A1 shared interface.

A point maps to canonical coordinates (x_c=l+u,w_r, y_c=t+v,h_r), then its containing patch is ((lfloor y_c/14floor,lfloor x_c/14floor)). Candidate target regions are fully valid 3×3 windows containing that patch. Select the window whose center is nearest to the canonical point; ties use row-major order. Context is the 5×5 window with the selected 3×3 region removed, clipped to the 32×32 grid and intersected with the valid mask. Empty/invalid target, empty context, or a zero/nonfinite pooled vector invalidates that side and skips the comparison. For normalized per-token features (T_p):
[
r=operatorname{L2Norm}(operatorname{mean}_{pin R}T_p),quad
c=operatorname{L2Norm}(operatorname{mean}_{pin C}T_p),quad z=r-c.
]
This is a fixed interface, not a claim that it captures the cue.

## 5. Prediction, reveal and update

For a pair, let (d=z_L-z_R). Before the comparison is available, restore the prior state, compute (a_L=w^	op z_L), (a_R=w^	op z_R), and (Delta=a_L-a_R), then write-once seal these continuous predictions and input/state hashes. The UI does not reveal the scores. Only after the prediction seal succeeds may the comparison be saved/revealed.

Map `left_stronger` to (q=+1), `right_stronger` to (q=-1), and `similar` to (q=0). A comparison updates only if it is not `unjudgeable`, both reference textures are `yes), and both point regions are valid. `no` or `uncertain` visibility, `unjudgeable`, and invalid regions are skips, never negative or tie constraints.

The sole scorer starts at (w=0), has no intercept, fixed (lambda=1), equal unit event weight, and minimizes
[
sum_t(q_t-w^	op d_t)^2+lambdalVert wVert^2.
]
For rows of (D), use float64 dual solve (w=D^	opoperatorname{solve}(DD^	op+lambda I,q)), with a stable linear solver and no explicit inverse. An accepted `similar` event is a valid (q=0) constraint. No other learner, loss, λ, or tuning is allowed.

## 6. Persistence, identity, revisions and isolation

Every event has a unique versioned ID. Write-once prediction seals exclude comparison labels. Feedback receipts are append-only and can only cite an existing prediction seal. Each accepted update writes an immutable model-state snapshot and digest before atomically replacing the current-state pointer. Startup reconstructs/validates the latest state from receipts and rejects duplicate consumption. If a saved comparison is corrected, record a higher revision with reason and rebuild from the legal event prefix; do not count it as a second comparison.

Single labels, confidence, raw notes, filenames, synthetic defect states and held-out labels are not scorer inputs. Held-out groups never update or tune the scorer. A fresh Python process must reload the persisted state and score a held-out synthetic pair. A permutation of held-out truth must leave the Stage A prediction bytes/hash and model state unchanged.

## 7. Frozen acceptance criteria

Before any synthetic evaluation:
- freeze this file and record SHA-256;
- record source/checkpoint identities and interpreter;
- use only the one registered feature and Ridge definition.

The software tests use `float64`, absolute tolerance (10^{-10}), relative tolerance zero for algebraic equivalence, and ≤1 original pixel for stable coordinate round trips. Required checks are the 15 items in the task prompt: zero initialization; parameter movement; positive one-example margin; defect-label/note/confidence independence; left/right antisymmetry; expected sign reversal; q=0 inclusion; invalid/unjudgeable skip; future-label noninterference; held-out defect-state noninterference; save/restart/reload equality; idempotent duplicate protection; and dual solution equality to an independent augmented normal-equation reference. The conflict fixture must demonstrate that saved single-image states point in the opposite direction from the comparison q actually consumed.

Deterministic algebraic/synthetic-adapter tests and actual frozen-DINO generated-image integration tests are reported separately. GUI acceptance additionally requires a real Windows Tk window rendering both synthetic images, independent fit/1:1/zoom/pan/point operations, UTF-8 controls, no metadata leakage, field persistence and restore, and left/right semantics. A rendered screenshot may be retained locally but never committed.

## 8. Stop boundary

This task creates a synthetic demo and a design note only. It creates no real queue, performs no real annotation, reads no real image or private label, and starts no real experiment. A successful synthetic loop authorizes no real use by itself.
