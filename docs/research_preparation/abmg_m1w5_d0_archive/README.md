# ABMG M1-W5-D0 | Archive and verification

Completed on Windows, 2026-12-28. D0.1, D0.2 and D0.3 passed. W4-R2 retains **FPR_CONSTRAINT_NOT_MET**. This archive contains a diagnostic only.

1. [Report and review question](REPORT.md) and [numeric supplement](TABLES.md)
2. [Frozen specification](DIAGNOSTIC_SPEC.md) and [pre-outcome lock verification note](LOCK_VERIFICATION_NOTE.md)
3. [Aggregate tables](SAFE_AGGREGATES.json) and [verification receipt](VERIFICATION.json)
4. [CPU verifier and synthetic tests](../../../scripts/research_abmg/m1w5_d0/)

## What was verified

The source baseline is commit `bd29ab163ab1672d53d25910e453a04e555dca58`. Verification records SHA-256 for seven historical producer Git blobs and the LF bytes of the D0 specification, verifier and tests. The previously pinned v22 source at commit `45f9ba81437003b519d1f217ba3268a5d2f13201` matched both the native source pin and R2 vendor receipt. Only static definitions were checked.

| Scope | Verification | Result |
|---|---|---|
| W4-R2 | Original lock serialization matched recovery, calibration and prediction references. Recovery bytes bound by calibration. Coverage equals public PASS summary. Prior 226 events and 36 checkpoint validations are receipt counts. | PASS |
| W4-R2 seals | Canonical self-digests, SEALED_BEFORE_TEST_SCORES then SEALED_BEFORE_TEST_TRUTH by status, flags and parent digest. Exact file hashes of trajectory and predictions. | PASS |
| R2 / W3 | Run manifests bind global file bytes. R2 cache validation PASS also binds its global file. Global payload self-digests checked. R2 binds product seal file bytes, W3 binds product payload digests. All four product self-digests and both W3 parent R2 file links checked. | PASS |
| Group and view rows | Four prediction and four group file hashes, both W4 per-product source receipt pairs and counts, 3,030 group self-digests and canonical list digests from raw ordered prediction lines. Only arm names needed from other R2 arms. | PASS |
| Object joins | 758/757 groups, 3,790/3,785 views per arm. Unique ordered camera/event keys and cache rows. Within-arm pre-feedback signatures match W4. W3 signs its own C1, R2 shared C0 plus four C1 states. | PASS |
| Effective starts | 114/112 states, 113/111 refreshes, 113 feedback events per product. Initialization and t+1 starts checked against recovery. All 1,515 last applicable indices, 3,030 maxima, thresholds and hard decisions matched exactly. | PASS |
| Binary | Both pretruth tables frozen together before selective projection. Exact order, identity, two classes and all endpoint and paired invariants matched. | PASS with limitation below |
| Minimal maps | Both manifests bound by R2 product seals and W3 references. Six NPY files read-only, byte lengths, SHA-256, shape and dtype checked. Order from producer and run, all int64 Top-32 digests, first argmax and maxima, untouched positions and M decisions matched. | PASS |
| Screen | 164 M FN, 26,240 selected positions, 278 joint candidates, zero boundary ambiguities. No anchor was removed. | PASS |

Canonical SHA-256 uses sorted compact UTF-8 JSON without the self-digest field. File hashes include the exact stored bytes. The historical lock's plain LF and CRLF forms both failed direct comparison. The exact mixed serialization passed before the first object read. The initial failed preflight was retained privately. No source repair was needed. The calibration seal has no independent clock proof. No independent historical digest for the R2 per-group truth file was found in the scoped chain. Today's private digest is for repeatability only. The run manifest's evaluation digest refers to a different file. The truth parser skips all historical arm values. Verification covers the specified receipts, not the current contents or availability of other historical assets.

The two products jointly covered 7,575 M maps, 5,938,800 positions and 242,400 selected positions including zeros. Six array files totaled 28,119,168 bytes, with 28,118,400 numeric bytes. Across all stages 23 private files totaling 55,395,186 bytes matched historical **file-byte** links. Canonical-only checks, unbound truth, source code and local outputs are outside that byte total. The successful diagnostic used Python 3.11.14 and NumPy 1.24.1, one math thread, 5.28125 process CPU seconds, 5.91838 wall seconds and 198,725,632 peak working-set bytes. Timing is internal to the successful CLI run, excluding interpreter imports, final receipt serialization, tests, preflight and Git. Combined session resource use was not measured.

## Reproduction under equivalent authorization

Use a checkout containing the reference commit and the original ignored output tree. Set the following environment variables to the local Python executable, the original repository's ignored ABMG output root, the lock-bound W4-R2 directory and the pinned v22 file. Keep the W2-R1 R2 development cache distinct from W4-R2. From the D0 checkout root in PowerShell, use a fresh destination each time.

```powershell
$Python = $env:ABMG_PYTHON
$Base = $env:ABMG_OUTPUT_ROOT
$W4 = $env:ABMG_W4_R2
$Source = $env:ABMG_PINNED_V22
$Run = Join-Path $Base ("m1w5_d0/" + [guid]::NewGuid().ToString("N"))
$Code = "scripts/research_abmg/m1w5_d0"
& $Python -B "$Code/test_diagnose.py"
if ($LASTEXITCODE -ne 0) { throw "Fixture failure" }
& $Python -B "$Code/diagnose.py" --r2 "$Base/m1w2_r1/20261216_01" `
    --w3 "$Base/m1w3/20261218_01" --w4 $W4 --source $Source --out $Run
```

Check stage fields and any closeout failure in the new verification receipt. The program checks Git ignore coverage, refuses to reuse the run directory, saves the invocation and freezes the label-free projection. Ten synthetic tests passed. The two public JSON files are the reviewed aggregate and verification outputs. In the aggregate file, scalar.products holds per-product cells, transitions, gross changes, timing and bit patterns. scalar.macro and macro_steps weight products equally. scalar.totals pools counts and includes descriptive pooled rates. Screen strata overlap where marked sensitive or all. No individual row, private seal digest, trace or input location is published.

No image, model, GPU, checkpoint, feature tensor, raw dataset, feedback tape, Mask, Type, protected set, previous-paper data, non-Binary outcome, or unrelated cache was used. No old validator, replay, new bootstrap, calibration, algorithm, gate or follow-up job was run.
