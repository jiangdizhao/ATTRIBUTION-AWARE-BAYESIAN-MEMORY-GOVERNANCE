# Real Pilot Design Note — Not Authorized or Implemented

This is a bounded design proposal only. A-II-0 created no real queue, opened no real images or human labels, and grants no permission to run this pilot.

## Candidate size and sampling safeguard

If separately approved after a corrected contract is reviewed and frozen, begin with only 6–8 image pairs. Do not expand to 30 or 48 pairs in this step. Any source selection, image identity, label access, or human annotation requires a new explicit authorization and an approved source list.

Treat the object/group relationship as a graph: each image and physical/sample group is a node, and each proposed comparison links the two displayed items and their group identities. Assign whole connected components to development or held-out roles before revealing comparison answers. No item or group in a comparison component may cross the split. This prevents a connected object or reused view from appearing in both feedback and evaluation.

The pilot should include a range of apparent disruption, including plausible normal structural seams/texture changes, but sample selection must be determined without model predictions or desired outcomes. Record selection rationale and difficulty before labels are revealed. A small pilot can check whether the task is answerable; it cannot establish transfer efficacy.

## Separate judgments

For each approved image, collect the single-image four-state judgement and optional location independently. For each approved pair, collect reference-texture visibility and the direct comparative answer (`left_stronger`, `right_stronger`, `similar`, `unjudgeable`) after a prediction seal. Do not derive the pair answer from two single-image states.

Where both single-image labels are binary, compute `q_binary = y_left - y_right` as a diagnostic comparison only. Compare it with the directly elicited pair `q`. Report disagreements and indeterminate support; do not substitute `q_binary` for the comparison response or train on the note, confidence or point role.

## Minimum preconditions for a later request

1. Correct the notation in a new contract version, review the real data/permission boundary, and freeze/hash it before any real label or evaluation is opened.
2. Approve the exact source and image/group list plus its usage and exposure record.
3. Define the connected-component split and the limited label access sequence in advance.
4. Confirm the GUI's four-state semantics, pair task, repeat policy and annotation cost with the researcher.
5. Predeclare learner and evaluator inputs and preserve a no-label-before-prediction seal.

No real queue, label file, image path, identity map or model evaluation was created for A-II-0.
