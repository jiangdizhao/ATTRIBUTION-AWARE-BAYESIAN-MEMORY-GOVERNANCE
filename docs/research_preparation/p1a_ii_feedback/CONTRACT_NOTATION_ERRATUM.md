# Frozen Contract Notation Erratum

**Recorded:** 2026-12-18, after the synthetic evaluation.
**Applies to:** `A_II_0_IMPLEMENTATION_CONTRACT.md`, SHA-256 `0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592`.

The frozen contract file has not been edited. During post-run review, its point-to-patch, region-pooling, and Ridge equations were found to have broken math markup: control sequences were split or omitted in the serialized text (sections 4–5). The surrounding prose remains readable, but those formula blocks are not a dependable literal specification. This is a documentation defect in the frozen artifact, not a change to the experiment after seeing the synthetic results.

The implementation that was tested uses the following concrete operations, visible in `scripts/research_d6/p1a_ii_feedback/feedback_core.py`:

- With source pixel index `(i_x, i_y)` and image dimensions `(W, H)`, use pixel-center coordinates `u=(i_x+0.5)/W`, `v=(i_y+0.5)/H`.
- For letterbox content rectangle offset `(l,t)` and resized dimensions `(W_r,H_r)`, map to `x_c=l+u*W_r`, `y_c=t+v*H_r`; the patch is `(row,col)=(floor(y_c/14), floor(x_c/14))` on the 32 by 32 grid.
- Among fully valid 3 by 3 windows containing that patch, choose the one with minimum squared distance from the point to the window center; ties use row-major `(row_start,col_start)`. The context is the clipped 5 by 5 window around the selected target minus the target, intersected with the valid-patch mask.
- Pool and normalize valid per-token features separately: `r=unit(mean(T_R))`, `c=unit(mean(T_C))`, `z=r-c`.
- For each eligible comparison, `d=z_left-z_right`, with `q=+1` for `left_stronger`, `q=-1` for `right_stronger`, and `q=0` for `similar`. The implemented learner minimizes `sum_i(q_i-w^T d_i)^2 + lambda*||w||_2^2` with `lambda=1`, no intercept, and a float64 dual solve.

These bullets are a post-run implementation clarification, **not** a replacement pre-registration and do not repair the original frozen contract. The acceptance report therefore marks `DATA_AND_UI_CONTRACT` as `UNVERIFIED`. Any use beyond this synthetic engineering exercise requires a separately reviewed and correctly rendered contract frozen before new evaluation.
