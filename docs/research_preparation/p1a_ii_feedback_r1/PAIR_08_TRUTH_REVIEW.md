# Pair-08 truth review

## Review order and status

The review status is **`CONTRADICTED`** for the registered pair-08 comparison direction. The visual review was completed and sealed before opening pair-08's stored prediction, score or scorer weights. The reviewer already knew the previously reported aggregate result was 0/2, so this was not a fully blind independent audit.

The review receipt and image/input evidence are local-only. The public-safe receipt SHA is `00638a225e779890895d0742ce8a94ddc6ab8409324e4abcc12fba83b15fc9e9`; the pre-score evidence SHA is `565c268d06a163d655171434931b92b861089bc9ba543497b55d4894590dd47d`.

## What was checked before score access

The generator specifies `syn-015` as `similar_b` with disruption strength 0.47 and `syn-016` as `parallel_fine` with strength 0.02. The registered source comparison was `syn-015` versus `syn-016`, `right_stronger`. R0's deterministic random left/right swap displayed `syn-016` on the left and `syn-015` on the right; the recorded displayed answer `left_stronger` is consistent with that swap. This is not a left/right bookkeeping error.

The displayed right item (`syn-015`) visibly interrupts the horizontal reference texture inside the central trace region. The displayed left item (`syn-016`) retains its regular parallel texture with only a faint aligned line. Reference texture is visible on both sides. Both Points map to valid canonical patch `(16,16)`; the selected target is the 3×3 window starting at `(15,15)`, includes the central trace/interruption, and has no overlap with the 5×5 context ring.

## Post-seal score audit

Only after the review seal was written, the original R0 output was read. The stored and freshly reconstructed pair-08 delta both equal `-0.017536534649226942`, predicting right stronger. The registered target was left stronger, but the reviewed visible-texture target is right stronger. Pair-07 remains wrong: its stored delta is `+0.009076366833439962`, predicting left stronger against its registered right-stronger answer. Thus:

- Original R0 registered result remains **0/2** and its files were not changed.
- A descriptive recount using the pair-08 review is **1/2**; no scorer was retrained.
- The recalculation is an audit of a possible label-direction defect, not a repaired preregistered result.

Within the fixed eight-pair fixture, a bounded contact-sheet check found no second similarly obvious directional contradiction: pair-07's stronger right interruption agrees with its recorded direction; pair-03 is a near/similar comparison; pair-05 and pair-06 were skipped because the reference/answer was not usable. This is a completeness check of the existing synthetic fixture, not an expanded sample search or independent physical-abrasion truth audit.

## Limits

The precise R0 as-run `features.py` hash is unavailable in the present source tree. The canonical pair-08 view was reconstructed with the current preprocessing implementation, so exact as-run preprocessing bytes cannot be certified. The single-reviewer visual judgment is about the synthetic texture-disruption definition, not physical abrasion truth.
