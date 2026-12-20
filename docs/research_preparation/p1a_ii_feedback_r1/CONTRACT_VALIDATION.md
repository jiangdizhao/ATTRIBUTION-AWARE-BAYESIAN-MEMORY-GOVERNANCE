# R1 contract validation

## Frozen identities

| Artifact | SHA-256 | Status |
| --- | --- | --- |
| R0 `A_II_0_IMPLEMENTATION_CONTRACT.md` | `0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592` | Preserved, unchanged |
| R1 `A_II_0_R1_IMPLEMENTATION_CONTRACT.md` | `b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a` | Frozen before controlled-response scoring |
| R1 freeze receipt | Local-only: `outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01/contract_freeze_seal.json` | Hash and checks verified |

The freeze receipt records zero illegal control bytes, balanced display-math fences, required formula/protocol terms, and that the R1 contract was frozen before controlled-response scores and before opening the R0 pair-08 score or scorer weights. The controlled-input receipt separately records that no response score or weight had been read at input freeze.

The contract includes readable LaTeX and equivalent plain-text statements for point mapping, valid target/context regions, normalized pooled relation vectors, pairwise Ridge, event timing, and the P/D intervention. The response zero tolerance was fixed at `1e-8`; the two seeds were fixed at 4101 and 4102. No parameter, region, feature layer, seed or replacement-image search was performed.

Four trailing-space line endings and the final blank line are deliberate bytes in the frozen Markdown contract. They are retained to preserve its registered SHA-256; the staged `git diff --check` reports only those exact frozen-byte whitespace entries. All other added files were checked after trimming accidental trailing blank lines.

## Input and feature identity

The authorized local R0 manifest SHA is `c29499da7405868e6a6a7d5d1f55365daab4171a0415160cd4ed62d707456358`. Its feature manifest SHA is `f6320801664d653d7dd87f932d566b77d72640b8113164c17214cf2cd5cfdfca`. R1 read cached synthetic pair relation vectors for event replay and did not re-extract the original 16-image feature set.

The controlled response used the frozen DINOv2 ViT-L/14 Reg4 interface, final `x_norm_patchtokens`, 1024 tokens of dimension 1024, float32, with the locally registered checkpoint SHA `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51` and hub source tree SHA `7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`. It processed only the four new synthetic controls.

## R0 as-run source limitation

The R0 `run_configuration.json` contains five module hashes. None matches the present tracked source bytes in the clean R1 worktree. This prevents claiming exact byte-for-byte reconstruction of the complete R0 source tree. The persisted R0 state and prediction receipts remain intact, load successfully, and the R1 replay reproduces the exact R0 state digest and held-out scores from the authorized cached features.

| Module | R0 recorded SHA-256 | Present source SHA-256 | Match |
| --- | --- | --- | --- |
| `annotator.py` | `595a89114002a51c87d02edf0075be1be79da2a6e2bc06e2a75b20cfab7d9ad4` | `490df9c71d9cb1ae4cbc06e1aff37178f64dbb12be953f7b7d5870398caa7e21` | No |
| `demo.py` | `7fd67d33e7c84c14acc7030bbc6731cbcc153d2f29b8ffd4b42b01e3b84ef6be` | `2c0d1044338d213bf9b8f5ad54c7a6282c8e376f0d200c38dcbceea959d75854` | No |
| `features.py` | `70972c9f0f961bd65080aae88d08155546949dbbaf3de5adf10c523f2a9e992d` | `e227d36264d2b43f50586205be85a16e4d8e108737ce6b70963c69598616b43c` | No |
| `feedback_core.py` | `1e0bc0b10bbb11182402a8ea6e52b2ae232a2cffd3c976e7e13054aab0060f2e` | `dc9d2dd5a5a8ae7fcd3df307b6b79067b5668366d5245874b461a0c86a8b4611` | No |
| `synthetic_fixture.py` | `05d2cc4c2fb525a53f625df08d7bd89e01b082257a99031255338a2153051f7f` | `bfbf41f220908690c54b7c4f202d4d4bf94b73e40f7e09fd749acb720f2c0fdd` | No |

The current R1 source hashes describe the archived R1 implementation, not the unavailable exact as-run R0 bytes. This gap does not change the R0 result or R1 acceptance status.
