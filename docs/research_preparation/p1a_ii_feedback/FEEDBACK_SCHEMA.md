# A-II-0 Feedback Schema

This schema describes the synthetic demonstrator. The single-image and pair-comparison records are distinct data products. Neither record contains a route for the UI to auto-convert one task's answer into the other.

## Single-image record

One record is saved for a single presentation. It contains a versioned presentation identity, synthetic item/group identity, four-state `surface_abrasion_visible` choice, confidence, optional point and point role, free-text note, elapsed time and revision metadata. The four states are `present`, `absent_assessable`, `unobservable_or_uncertain`, and `not_applicable`. These fields are descriptive single-image annotations and **are not inputs to the pairwise scorer**.

## Pair input sealed before comparison

For each presentation, the sealed input records:

- pair and revision identity, presentation order/kind, and randomized displayed left/right item roles;
- left/right synthetic item and object-group identities, image hashes and source dimensions;
- separate left/right point pixel and normalized coordinates, canonical geometry, mapped patch, and validity;
- per-side reference-texture visibility (`yes`, `no`, or `uncertain`);
- the fixed cue identifier and timing before the prediction seal.

The GUI does not show IDs, filenames, single-image answers, model scores, source class, or fixture truth. Before comparison options are enabled, the program stores write-once left/right scores, their difference, feature/input hashes and the prior model-state identity. No comparison choice, `q`, single-image label, confidence, or explanation is allowed in that prediction object.

## Pair feedback after seal

After a valid prediction seal, the annotator can provide:

- `left_stronger`, `right_stronger`, `similar`, or `unjudgeable`;
- comparison confidence;
- a raw Unicode explanation (retained for audit, excluded from learning);
- separate left/right point and reference-texture visibility, timing and revision metadata.

The scorer target is `q=+1`, `q=-1`, or `q=0` for the first three choices. `unjudgeable` is not an implicit tie. A comparison is skipped unless both reference textures are `yes`, both regions are valid, and the comparison is judgeable. `no` and `uncertain` visibility never become negative or tie constraints.

## Persistence and revision

Input seals are immutable. Feedback receipts cite an existing seal and are append-only. Accepted updates create an immutable state snapshot and update a state pointer. Duplicate event consumption is rejected. A correction creates an explicit higher revision with a reason; it replaces a permitted tail event after rebuilding from its legal prior state and is not counted twice. Corrections that would invalidate later events require replay from an allowed prefix.

The synthetic event schema is not a real annotation queue. `outputs/` contains the complete synthetic-only records and remains Git-ignored.
