# Controlled synthetic visual response

## Frozen intervention

Two backgrounds were fixed before response scoring (A/seed 4101 and B/seed 4102). Each has one preserved-texture image P and one disrupted-texture image D, four newly generated images total. Each P/D pair uses the same base, deterministic noise, reference stripes, outer trace, dimensions and preprocessing. The only pixel intervention removes the stripe component inside the frozen central ellipse `[214,214,234,234)` in D.

Before reading scores or weights, input checks sealed the image and canonical-input hashes. In both pairs, pixels outside the intervention were exactly equal; the target `R` covered the intervention and Point; Point was valid; target and context did not overlap; both reference flanks were visible. The target/context contained 9/16 patches. Central texture-energy gaps P−D were 14.07754 and 13.96891, above the frozen minimum 5. The mean absolute difference in normalized canonical input was 0.30974656 for both pairs, above the frozen minimum 0.02.

The pre-score input-seal SHA is `93d4411d7ae39799022262ad4759164637eb61f9cc408c366e2c347c7211ec8f`. The four synthetic images and their normalized tensors remain local-only.

## Frozen readout

The existing DINOv2 ViT-L/14 Reg4 feature convention and R0 persistent Pairwise Ridge state were used. No new head was trained. The final R1 event-loop-v2 state digest equals the state used for these calculations. No label or answer entered controlled-feature extraction or scoring.

The four feature bundles and response receipt are local-only. The response runner was later changed only to require the local R0 source path as an explicit CLI argument; its extraction and scoring calculations were not changed. The exact runner-file SHA at the original scoring invocation was not captured, so this narrow source-byte provenance item remains unknown. The feature-manifest and response hashes, frozen checkpoint identity and exact final-v2 state digest are available.

| Background | a(P) | a(D) | Δa = a(D)−a(P) | ‖rD−rP‖₂ | ‖cD−cP‖₂ | ‖zD−zP‖₂ | Sign with ε=1e−8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | -0.0060196554 | 0.0313478737 | **+0.0373675290** | 0.41125670 | 0.21371427 | 0.33491537 | Positive |
| B | -0.0084032785 | 0.0188249345 | **+0.0272282131** | 0.41711366 | 0.18689014 | 0.32213097 | Positive |

The readout responded in the expected direction on both fixed synthetic controls. These two pairs are not a statistical-power experiment and do not establish real-image validity, concept learning, product transfer or generalization. They support only the frozen readout's response to these two precisely controlled texture interventions.
