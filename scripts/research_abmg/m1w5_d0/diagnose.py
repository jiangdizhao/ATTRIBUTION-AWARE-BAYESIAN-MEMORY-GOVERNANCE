"""Retrospective D0. No historical modules imported or executed."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import ast
import bisect
import ctypes
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / "docs/research_preparation"
ARCHIVE = DOC / "abmg_m1w5_d0_archive"
REF = "bd29ab163ab1672d53d25910e453a04e555dca58"
V22 = "45f9ba81437003b519d1f217ba3268a5d2f13201"
SOURCE = "test_phase3_AIF_simplified_v22.py"
B, M = "B-cap", "B-mask-fixed"
ORDER = ("B0", "B1", "B-count-fixed", M)
P, S = "porcelain_doll", "sim_card_set"
SIZE = {P: (758, 114, [554, 595]), S: (757, 112, [493, 493])}
F, CAP = 0.02 - 1e-5, 0.20
OUT = ["TP", "TN", "FP", "FN"]
FLIP = ["FP-TN", "FN-TP", "TN-FP", "TP-FN"]
STABLE = ["FP-FP", "FN-FN", "TP-TP", "TN-TN"]
CLASSES = ["score", "threshold", "either", "joint"]
NOFLIP = ["score_offset", "threshold_offset", "both_zero", "ds_zero", "dt_zero",
          "reinforce", "exact_cancel", "partial_cancel"]
BITS = ["00", "10", "01", "11"]
RATES = ["FPR", "FNR", "BER"]
LOG = {}
BOUND = {}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def save(path, obj):
    with path.open("xb") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False).encode() + b"\n")


def read(path, expected=None):
    raw = path.read_bytes()
    digest = sha(raw)
    LOG[str(path)] = [digest, len(raw)]
    if expected is not None:
        check(digest == expected, "file digest " + path.name)
        BOUND[str(path)] = len(raw)
    return raw


def receipt(root, name, expected=None):
    return json.loads(read(root / (name + ".local-only.json"), expected))


def verify(obj, field="seal_sha256"):
    check(sha(canonical({k: v for k, v in obj.items() if k != field})) == obj[field],
          "canonical " + field)


def blob(path):
    return subprocess.check_output(["git", "show", REF + ":" + path.relative_to(ROOT).as_posix()],
                                   cwd=ROOT)


def pin(path):
    raw = blob(path)
    check(path.read_bytes().replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n"),
          "historical producer mismatch")
    return raw


def validate_order(arms):
    check(tuple(arms) == ORDER, "arm order")


def local_contract():
    code = HERE.parent
    paths = ["m1w2_r1/run_m1w2_r1.py", "m1w3/replay_bcap.py", "m1w3/bcap_engine.py",
             "m1w4_r2/restore_and_calibrate.py", "m1w4_r2/evaluate_sealed_predictions.py",
             "m1w1/native_runtime.py", "m1w1/native_writer.py"]
    producers = {x: pin(code / x) for x in paths}
    validate_order(next(ast.literal_eval(n.value) for n in ast.parse(producers[paths[0]]).body
                        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ARMS"))
    w4 = DOC / "abmg_m1w4_r2_archive"
    summary = json.loads(pin(DOC / "abmg_m1w3_archive/WRITE_MECHANISM_SUMMARY.json"))
    check(summary["status"] == "COMPLETE", "W3 summary")
    for p, (_, _, fills) in SIZE.items():
        arms = summary["products"][p]["arms"]
        check([arms[a]["final_c1"]["first_capacity_group_index"] for a in (B, M)] == fills,
              "fill timing")
    return (json.loads(pin(w4 / "SAFE_STATE_COVERAGE.json")),
            json.loads(pin(w4 / "SAFE_EVALUATION_RESULTS.json")),
            {x: sha(v) for x, v in producers.items()})


def selective(data, wanted):
    # Skip entire unwanted values structurally, including nested lists of arm scores.
    i = 0
    values = {}
    seen = set()

    def skip():
        nonlocal i
        while data[i] in b" \r\n\t":
            i += 1

    def string_end(j):
        check(data[j] == 34, "string")
        j += 1
        while data[j] != 34:
            j += 2 if data[j] == 92 else 1
        return j + 1

    skip()
    check(data[i] == 123, "object")
    i += 1
    while True:
        skip()
        if data[i] == 125:
            break
        stop = string_end(i)
        key = json.loads(data[i:stop])
        check(key not in seen, "duplicate key")
        seen.add(key)
        i = stop
        skip()
        check(data[i] == 58, "colon")
        i += 1
        skip()
        start = i
        stack = []
        while stack or data[i] not in b",}":
            c = data[i]
            if c == 34:
                i = string_end(i)
                continue
            if c in (91, 123):
                stack.append(c + 2)
            if c in (93, 125):
                check(stack.pop() == c, "unbalanced")
            i += 1
        if key in wanted:
            values[key] = json.loads(data[start:i])
        if data[i] == 125:
            break
        i += 1
    check(not data[i+1:].strip(), "trailing data")
    if set(values) != wanted:
        raise KeyError(sorted(wanted - set(values)))
    return values


def w4_inputs(root, coverage, audit):
    c = receipt(root, "calibration_seal")
    d = receipt(root, "prediction_seal")
    verify(c)
    verify(d)
    lock = DOC / "abmg_m1w4_r2_archive/ANALYSIS_LOCK.md"
    old = pin(lock)
    actual = read(lock)
    digest = c["analysis_lock_sha256"]
    # The execution supplement follows line 84. Compare only a byte serialization
    # of the pinned text, without writing to any historical location.
    lines = old.splitlines(keepends=True)
    check(len(lines) == 129 and lines[86].startswith(b"## M1-W4-R2 execution lock"), "lock layout")
    original = b"".join(lines[:84]).replace(b"\n", b"\r\n") + b"".join(lines[84:])
    check(original.replace(b"\r\n", b"\n") == old and sha(original) == digest, "lock bytes")
    audit["lock_match"] = dict(checkout=sha(actual) == digest, git_blob=sha(old) == digest,
                               same_normalized_text=True, mixed_ending_exact_match=True)
    rec = receipt(root, "state_recovery", c["state_recovery_sha256"])
    cov = receipt(root, "state_coverage")
    check(cov == coverage and cov["status"] == rec["status"] == "PASS" and
          rec["analysis_lock_sha256"] == digest == d["analysis_lock_sha256"] and
          rec["direct_checkpoint_files_verified"] == cov["direct_checkpoint_files_verified"] == 36
          and c["private_whitelist_sha256"] == rec["private_whitelist_sha256"], "recovery binding")
    check(c["status"] == "SEALED_BEFORE_TEST_SCORES" and
          d["status"] == "SEALED_BEFORE_TEST_TRUTH" and not c["test_prediction_score_sources_read"]
          and not any(r["test_truth_read"] for r in (c, d, rec))
          and d["calibration_seal_sha256"] == c["seal_sha256"], "W4 sequence")
    objs = list(map(json.loads, read(root / "sealed_predictions.local-only.jsonl",
                                    d["prediction_rows_sha256"]).splitlines()))
    ts = list(map(json.loads, read(root / "threshold_trajectory.local-only.jsonl",
                                  c["threshold_trajectory_sha256"]).splitlines()))
    states = rec["state_rows_local_only"]
    check(len(objs) == d["prediction_rows"] == 1515 and
          len(ts) == len(states) == c["state_count_total"] == 226, "W4 counts")
    for rows, col in [(objs, 0), (ts, 1), (states, 1)]:
        check([x["product"] for x in rows] == [p for p in SIZE for _ in range(SIZE[p][col])],
              "product blocks")
    starts = {}
    for p, (n, m, _) in SIZE.items():
        t = [x for x in ts if x["product"] == p]
        st = [x for x in states if x["product"] == p]
        check(d["products"][p]["group_count"] == n and
              cov["products"][p]["required_states"] == m, "W4 coverage")
        for z in [rec["product_results"][p], c["products"][p]]:
            check(z["state_status"] == "PASS" and z["state_count"] == m and
                  z["query_count"] == z["event_digests_verified"] ==
                  z["verified_feedback_disclosures_after_group_seal"] == 113 and
                  z["trigger_count"] == m-1 and
                  z["direct_r2_checkpoints_verified"] == z["direct_bcap_checkpoints_verified"] == 9
                  and z["trigger_group_indices"] == [x["group_index"] for x in t[1:]], "calendar")
        dates = []
        for i, (x, y) in enumerate(zip(t, st)):
            g = x["group_index"]
            start = x["effective_start_group_index"]
            check(i == x["state_index"] == y["state_index"] and g == y["group_index"] and
                  x["query_count"] == y["query_count"] and
                  all(math.isfinite(x["arms"][a]["threshold_effective"]) for a in (B, M)),
                  "threshold metadata")
            if i:
                check(dates[-1] < start == g+1 <= n and y["status"] == "POST_TRIGGER_STATE_MATCHED"
                      and t[i-1]["query_count"] < x["query_count"] <= 113, "effective date")
            else:
                check(start == x["query_count"] == 0 and g is None and
                      y["status"] == "INITIAL_STATE_MATCHED", "initial")
            dates.append(start)
        starts[p] = (t, dates)
    audit["W4"] = dict(self_seals=2, bound_files=3, prior_checkpoint_count=36,
                       prior_feedback=226, threshold_rows=226, predictions=1515)
    return objs, starts, d["source_prediction_receipts"]


def chain(root, arm):
    run = receipt(root, "run_manifest")
    glob = receipt(root, "global_seal", run["global_seal_sha256"])
    verify(glob, "global_seal_sha256" if arm == M else "seal_sha256")
    check(run["status"] == glob["status"] == "SEALED_COMPLETE" and
          set(glob["products"]) == set(SIZE), "global status")
    if arm == M:
        validate_order(run["arms"])
        cache = receipt(root, "cache_validation")
        check(cache["status"] == "PASS" and cache["checkpoint_snapshots_restored"] == 18
              and cache["global_seal_sha256"] == run["global_seal_sha256"]
              and glob["all_products_and_arms_sealed_before_evaluation_labels"], "R2 status")
    else:
        check(glob["all_product_predictions_sealed_before_evaluation_labels"], "W3 status")
    return glob["products"], run


def views(root, arm, p, ref, source, objects):
    n = SIZE[p][0]
    folder = root / p
    final = receipt(folder, "final_seal", ref["seal_sha256"] if arm == M else None)
    verify(final)
    check(final["product"] == p and final["status"] == "SEALED_COMPLETE"
          and final["group_count"] == n and final["view_count"] == 5*n and
          final["query_count"] == 113, "product seal")
    if arm == B:
        check(all(final[k] == ref[k] for k in ("seal_sha256", "group_seal_sha256", "query_count"))
              and final["c1_capacity"] == 1024, "W3 product link")
    suffix = ".jsonl" if arm == M else ".local-only.jsonl"
    sk = "r2_mask_prediction_sha256" if arm == M else "m1w3_cap_prediction_sha256"
    check(final["prediction_sha256"] == ref["prediction_sha256"] == source[sk] and
          source["mask_view_rows"] == source["cap_view_rows"] == 5*n and
          source["object_groups"] == n, "source receipt")
    lines = read(folder / ("sealed_predictions"+suffix), source[sk]).splitlines()
    seals = read(folder / ("group_seals"+suffix), final["group_seal_sha256"]).splitlines()
    width = 20 if arm == M else 5
    check(len(lines) == width*n and len(seals) == n, "sealed lengths")
    result = []
    for i, (obj, seal) in enumerate(zip(objects, seals)):
        row = json.loads(seal)
        verify(row, "group_seal_sha256")
        chunk = lines[i*width:(i+1)*width]
        check(row["product"] == p and row["group_index"] == i and row["group_id"] == obj["group_id"]
              and row["view_count"] == 5 and row["status"] == "SEALED_BEFORE_FEEDBACK" and
              sha(b"[" + b",".join(chunk) + b"]") == row["prediction_rows_sha256"], "group binding")
        fields = {"product", "group_index", "group_id", "camera_id", "event_id", "cache_row",
                  "state_signature", "score", "c0_score"}
        if arm == M:
            check(row["arm_count"] == 4 and final["group_prediction_rows_contain_no_labels"],
                  "R2 group")
            for k in range(0, 20, 4):
                validate_order([selective(x, {"arm"})["arm"] for x in chunk[k:k+4]])
            chunk = chunk[3::4]
            fields |= {"winner_patch_id", "top32_ids_sha256"}
        else:
            check(row["prediction_rows_contain_no_labels"] and
                  row["state_signature"] == obj["score_source_state_signature"][B], "B group")
        result.append([selective(x, fields) for x in chunk])
    return final, result


def parity(obj, group, arm, i):
    sig = obj["score_source_state_signature"][arm]
    check(len(group) == len(obj["view_event_ids"]) == 5 and sig and obj["group_index"] == i,
          "view count/order")
    for j, v in enumerate(group):
        check(v["group_index"] == i and v["product"] == obj["product"] and
              v["group_id"] == obj["group_id"] and v["camera_id"] == j+1 and
              v["event_id"] == obj["view_event_ids"][j] and v["event_id"] and
              v["cache_row"] == 5*i+j and v["state_signature"] == sig and
              math.isfinite(v["score"]) and math.isfinite(v["c0_score"]), "view identity")
    score = max(x["score"] for x in group)
    check(score == obj["object_scores"][arm], "view maximum")
    return [v["camera_id"] for v in group if v["score"] == score]


def scalar(b, m, tb, tm):
    bits = [int(b >= tb), int(m >= tb), int(b >= tm), int(m >= tm)]
    x, y, z, w = bits
    a, h = y != x, z != x
    ds, dt, mb, mm = m-b, tm-tb, b-tb, m-tm
    dm = mm-mb
    check(abs(dm-(ds-dt)) <= 1e-14, "margin arithmetic")
    if x != w:
        kind = {(1, 0): "score", (0, 1): "threshold", (1, 1): "either", (0, 0): "joint"}[a, h]
        check(not (x and ds > 0 and dt <= ds or w and ds < 0 and dt >= ds), "signs")
    else:
        check(not (a and h), "impossible offsets")
        kind = ("score_offset" if a else "threshold_offset" if h else
                "both_zero" if ds == dt == 0 else "ds_zero" if ds == 0 else
                "dt_zero" if dt == 0 else "reinforce" if ds*dt < 0 else
                "exact_cancel" if ds == dt else "partial_cancel")
    sens = ("both" if a and w != z else "B_only" if a else "M_only" if w != z else "neither")
    return dict(bits=bits, ds=ds, dt=dt, m_B=mb, m_M=mm, dm=dm, a=a, h=h, kind=kind, sens=sens)


def effective(dates, i):
    return bisect.bisect_right(dates, i)-1


def freeze(args, audit, coverage):
    objects, calendar, sources = w4_inputs(args.w4, coverage, audit)
    rg, run = chain(args.r2, M)
    wg, _ = chain(args.w3, B)
    rows, links = {}, {}
    for p, (n, _, fills) in SIZE.items():
        group = [o for o in objects if o["product"] == p]
        check(len({o["group_id"] for o in group if o["group_id"]}) == n and
              len({e for o in group for e in o["view_event_ids"]}) == 5*n, "unique IDs")
        rf, mv = views(args.r2, M, p, rg[p], sources[p], group)
        wf, bv = views(args.w3, B, p, wg[p], sources[p], group)
        check(wf["r2_final_seal_sha256"] == rg[p]["seal_sha256"] and
              wf["write_summary"]["final_c1"]["first_capacity_group_index"] == fills[0],
              "W3 parent and fill")
        links[p] = (rf["derived_cache_manifest_sha256"], wf["r2_cache_manifest_sha256"])
        ts, dates = calendar[p]
        rows[p] = []
        for i, o in enumerate(group):
            wins = [parity(o, g, a, i) for g, a in ((bv[i], B), (mv[i], M))]
            check(all(u["c0_score"] == v["c0_score"] for u, v in zip(bv[i], mv[i])), "shared base")
            k = effective(dates, i)
            tb, tm = [float(ts[k]["arms"][a]["threshold_effective"]) for a in (B, M)]
            check(o["threshold_source_state_index"] == k and o["thresholds"] == {B: tb, M: tm},
                  "effective threshold")
            r = scalar(float(o["object_scores"][B]), float(o["object_scores"][M]), tb, tm)
            check(o["predictions"] == {B: r["bits"][0], M: r["bits"][3]}, "sealed decision")
            rows[p].append(dict(**r, **o, wins=wins, phase=sum(i > t for t in fills), views=mv[i]))
    dest = args.out / "pretruth.json"
    save(dest, rows)
    locked = sha(dest.read_bytes())
    save(args.out / "pretruth.seal.json", dict(digest=locked, objects=1515))
    audit["scalar_sources"] = dict(global_seals=2, product_seals=4, group_seals=3030,
                                    view_maxima=3030, view_rows_per_arm=7575, decisions=3030,
                                    threshold_indices=1515, pretruth_frozen=True)
    return json.loads(read(dest, locked)), links, run["vendor_receipt"]


def truth(p, root, rows):
    proj = selective(read(root / p / "per_group_evaluation.local-only.json"),
                     {"group_ids", "group_indices", "labels"})
    labels = proj["labels"]
    check(proj["group_ids"] == [r["group_id"] for r in rows] and
          proj["group_indices"] == list(range(len(rows))) and len(labels) == len(rows)
          and set(labels) == {0, 1} and all(type(y) is int for y in labels), "Binary projection")
    for r, y in zip(rows, labels):
        r["y"] = y
        r["out"] = [("TP" if bit else "FN") if y else ("FP" if bit else "TN")
                    for bit in r["bits"]]
        r["transition"] = r["out"][0]+"-"+r["out"][3]


def freq(values, keys):
    c = Counter(values)
    check(set(c) <= set(keys), "category")
    return {k: c[k] for k in keys}


def quant(values):
    return np.quantile(values, [.25, .5, .75]).tolist() if values else None


def confusion(rows, j):
    d = freq((r["out"][j] for r in rows), OUT)
    fp = d["FP"]/(d["TN"]+d["FP"])
    fn = d["FN"]/(d["TP"]+d["FN"])
    return dict(**d, FPR=fp, FNR=fn, BER=(fp+fn)/2)


def paths(rows, cells):
    steps = {}
    for mid in (1, 2):
        for i, j in ((0, mid), (mid, 3)):
            u, v = cells[BITS[i]], cells[BITS[j]]
            gross = {}
            for error, good in [("FP", "TN"), ("FN", "TP")]:
                total = u[error]+u[good]
                up = sum(r["out"][i] == good and r["out"][j] == error for r in rows)
                down = sum(r["out"][i] == error and r["out"][j] == good for r in rows)
                check(up-down == v[error]-u[error], "gross reconciliation")
                gross[error] = dict(new=up, fixed=down, new_pp=100*up/total, fixed_pp=100*down/total)
            steps[BITS[i]+"-"+BITS[j]] = dict(gross=gross,
                                              pp={k: 100*(v[k]-u[k]) for k in RATES})
        for k in RATES:
            a = steps["00-"+BITS[mid]]["pp"][k]
            b = steps[BITS[mid]+"-11"]["pp"][k]
            check(abs((a+b)/100-(cells["11"][k]-cells["00"][k])) < 1e-14, "path sum")
    return steps


def transitions(rows):
    return freq((r["transition"] for r in rows), FLIP+STABLE)


def scalar_table(rows):
    cells = {k: confusion(rows, j) for j, k in enumerate(BITS)}
    trans = {}
    for t in FLIP+STABLE:
        rr = [r for r in rows if r["transition"] == t]
        trans[t] = dict(n=len(rr), classes=freq((r["kind"] for r in rr),
                                                CLASSES if t in FLIP else NOFLIP),
                        quartiles={k: quant([r[k] for r in rr]) for k in ("ds", "dt", "dm")},
                        both_up=sum(r["ds"] > 0 and r["dt"] > 0 for r in rr),
                        both_down=sum(r["ds"] < 0 and r["dt"] < 0 for r in rr))
    patterns = {str(y): freq(("".join(map(str, r["bits"])) for r in rows if r["y"] == y),
                             [format(i, "04b") for i in range(16)]) for y in (0, 1)}
    w = [r["wins"] for r in rows]
    cameras = dict(B_ties=sum(len(b)>1 for b, m in w), M_ties=sum(len(m)>1 for b, m in w),
                   set_changed=sum(b != m for b, m in w),
                   disjoint=sum(not set(b).intersection(m) for b, m in w))
    phases = {}
    for j in range(3):
        part = [r for r in rows if r["phase"] == j]
        phases[str(j)] = dict(n=len(part), transitions=transitions(part),
                              flip_classes=freq((r["kind"] for r in part if r["transition"] in FLIP),
                                                CLASSES))
    return dict(n=len(rows), cells=cells, paths=paths(rows, cells), transitions=trans,
                patterns=patterns, cameras=cameras, capacity=phases,
                new_FN_score_crossings=sens_counts([r for r in rows if r["transition"] == "TP-FN"]))


def sens_counts(rows):
    return freq((r["sens"] for r in rows), ["B_only", "M_only", "both", "neither"])


def scalar_results(rows, reference):
    result = {}
    for p, rr in rows.items():
        tab = scalar_table(rr)
        for k, arm in (("00", B), ("11", M)):
            expected = reference["products"][p]["arms"][arm]
            check(all(expected[j] == tab["cells"][k][j] for j in OUT), "confusion")
            tab["cells"][k]["W4_reference"] = {j: expected[j] for j in ("AUROC", "AP")}
        check(list(transitions(rr).values())[:4] == ([9, 66, 9, 5] if p == P else [12, 18, 4, 10]),
              "paired invariants")
        result[p] = tab
    macro = {j: {k: sum(result[p]["cells"][j][k] for p in SIZE)/2 for k in RATES} for j in BITS}
    steps = {}
    for step in result[P]["paths"]:
        pair = [result[p]["paths"][step] for p in SIZE]
        steps[step] = dict(pp={k: sum(x["pp"][k] for x in pair)/2 for k in RATES},
                           gross={e: {k: sum(x["gross"][e][k] for x in pair)/2
                                      for k in ("new_pp", "fixed_pp")} for e in ("FP", "FN")})
    all_rows = rows[P]+rows[S]
    delta = macro["00"]["FNR"]-macro["11"]["FNR"]
    check(len(all_rows) == 1515 and list(transitions(all_rows).values()) ==
          [21, 84, 13, 15, 39, 149, 777, 417] and abs(delta-.06686821304010113) <= 1e-14
          and reference["verdict"] == "FPR_CONSTRAINT_NOT_MET" and
          sum(result[p]["cells"][j]["FPR"] > .1 for p in SIZE for j in ("00", "11")) == 3,
          "overall parity")
    return dict(products=result, macro=macro, macro_steps=steps, B_minus_M_FNR=delta,
                totals=scalar_table(all_rows), fixed=105, harmed=28, net=77, unchanged=1382,
                W4_conditional_CI=reference["paired_block_bootstrap"]["equal_product_macro_delta_FNR"]
                ["ci95_percentile"])


def arrays(root, p, links):
    folder = root / p / "feature_cache"
    check(links[0] == links[1], "derived manifest reference")
    manifest = receipt(folder, "derived_cache_manifest", links[0])
    check(manifest["product"] == p and manifest["schema"] == "abmg.m1w2_r1.derived_cache.v1",
          "derived manifest")
    n = SIZE[p][0]*5
    aa = []
    size = 0
    for name, shape, dtype in (("base_maps.npy", (n, 784), np.float32),
                               ("top32_patch_ids.npy", (n, 32), np.uint16),
                               ("c1_deltas.npy", (n, 4, 32), np.float32)):
        path = folder / name
        ref = manifest["files"][name]
        check(path.stat().st_size == ref["bytes"], "array bytes")
        read(path, ref["sha256"])
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        check(x.shape == shape and x.dtype == dtype and not x.flags.writeable, "array schema")
        aa.append(x)
        size += ref["bytes"]
    return aa, size


def rebuild(b, ids, c, v):
    ii = ids.astype(np.int64)
    check(len(set(ii)) == len(ii) == 32 and 0 <= ii.min() and ii.max() < 784
          and sha(ii.tobytes()) == v["top32_ids_sha256"], "ordered IDs")
    check(np.isfinite(b).all() and np.isfinite(c).all(), "finite inputs")
    s = b.copy()
    s[ii] += c
    untouched = np.ones(784, dtype=bool)
    untouched[ii] = False
    check(np.isfinite(s).all() and float(b.max()) == v["c0_score"] and
          int(s.argmax()) == v["winner_patch_id"] and float(s.max()) == v["score"] and
          s[untouched].tobytes() == b[untouched].tobytes(), "map parity")
    return s


def envelope(b, s, tau):
    base, score = float(b.max()), float(s.max())
    low, high = float(np.minimum(b, s).max()), float(np.maximum(b, s).max())
    check(low <= min(base, score) and high == max(base, score), "envelope")
    cat = "forced_positive" if low >= tau else "forced_negative" if high < tau else "mutable"
    return dict(S0=base, L=low, U=high, category=cat)


def patches(rows, aa):
    base, ids, delta = aa
    for r in rows:
        bs, ss, selected = [], [], []
        tau = r["thresholds"][M]
        for v in r["views"]:
            i = v["cache_row"]
            b, ii, c = base[i].copy(), ids[i], delta[i, ORDER.index(M)]
            s = rebuild(b, ii, c, v)
            bs.append(b)
            ss.append(s)
            if r["out"][3] == "FN":
                selected.extend((i, int(k), j, float(b[k]), float(s[k]), float(c[j]))
                                for j, k in enumerate(ii))
        bs, ss = np.stack(bs), np.stack(ss)
        check(float(ss.max()) == r["object_scores"][M] and
              int(float(ss.max()) >= tau) == r["bits"][3], "M object parity")
        r.update(envelope(bs, ss, tau))
        r["selected"] = selected


def bounds(rows):
    cats = ["forced_positive", "forced_negative", "mutable"]
    table = {o: freq((r["category"] for r in rows if r["out"][3] == o), cats) for o in OUT}
    splits = {t: freq((r["category"] for r in rows if r["transition"] == t), cats)
              for t in FLIP+STABLE}
    n = sum(r["y"] == 0 for r in rows)
    a = len(rows)-n
    best = [table["FP"]["forced_positive"], table["FN"]["forced_negative"]]
    worst = [sum(table["FP"].values())+table["TN"]["mutable"],
             sum(table["FN"].values())+table["TP"]["mutable"]]
    check(all(table[o]["forced_negative"] == 0 for o in ("FP", "TP")) and
          all(table[o]["forced_positive"] == 0 for o in ("FN", "TN")), "forced endpoints")
    return dict(table=table, transitions=splits, exposed_repairs=sum(splits[t]["mutable"]
                for t in FLIP[:2]), normal=n, anomaly=a, best_FP_FN=best, worst_FP_FN=worst,
                best_errors=sum(best), worst_errors=sum(worst), FPR_floor=best[0]/n,
                FNR_floor=best[1]/a, allowed_FP=n//10,
                net_FP_needed=sum(table["FP"].values())-n//10,
                feasibility="IMPOSSIBLE" if best[0] > n//10 else "NOT_RULED_OUT_BY_BOUND")


def constants(source, vendor):
    raw = read(source, "bfc871d5a9a32b2f5bdb9d7aab5177e702dec2e1110a6632f20bd13c20fcba30")
    check(vendor["commit"] == V22 and vendor["status"] == "PINNED_SNAPSHOT_VERIFIED" and
          [f["sha256"] for f in vendor["files"] if f["path"] == SOURCE] == [sha(raw)],
          "pinned readout")
    check(all(x in raw for x in (b"self.cfg.beta_min - 1e-5", b"float(self.cfg.beta_max)",
                                 b"and same_sign:", b"(w.sum(dim=1) + 1e-6)")), "profile")
    runtime = pin(HERE.parent / "m1w1/native_runtime.py")
    check(b'"beta_min": 0.02, "beta_max": 0.20' in runtime and
          b"delta = codebook.apply(q)" in runtime, "native constants")


def necessary(b, s, c, tau):
    g = 8*float(np.finfo(np.float32).eps)*max(1., abs(b), abs(s), abs(c), abs(tau))
    t = tau-b
    cond = [s < tau, c > F, b+CAP >= tau]
    slack = [tau-s, c-F, b+CAP-tau, t-c]
    strict = min(slack) > g
    ambiguous = not strict and min(slack) >= -g
    return dict(cond=cond, joint=all(cond), strict=strict, ambiguous=ambiguous,
                shortfall=tau-s, alpha=(t-c)/(t-F) if strict else None)


def screen(rows):
    for r in rows:
        if r["out"][3] != "FN":
            continue
        check(len(r["selected"]) == 160, "FN selected positions")
        r["screen"] = []
        for i, k, j, b, s, c in r["selected"]:
            z = necessary(b, s, c, r["thresholds"][M])
            r["screen"].append(dict(**z, cache_row=i, patch=k, ordinal=j))


def stratum(rows):
    all_p = [z for r in rows for z in r["screen"]]
    result = dict(objects=len(rows), positions=len(all_p), sensitivity=sens_counts(rows),
                  conditions=[sum(z["cond"][i] for z in all_p) for i in range(3)],
                  all_shortfall_quartiles=quant([z["shortfall"] for z in all_p]))
    for key in ["joint", "ambiguous", "strict"]:
        matched = [r for r in rows if any(z[key] for z in r["screen"])]
        hit = [z for z in all_p if z[key]]
        sig = {(r["product"], r["score_source_state_signature"][M]) for r in matched}
        result[key] = dict(objects=len(matched), query_positions=len(hit), signatures=len(sig),
                           view_rows=len({(r["product"], z["cache_row"]) for r in matched
                                          for z in r["screen"] if z[key]}),
                           shortfall_quartiles=quant([z["shortfall"] for z in hit]))
        if key == "strict":
            minima = [min(z["alpha"] for z in r["screen"] if z[key]) for r in matched]
            result["alpha_min_five_number"] = (np.quantile(minima, [0, .25, .5, .75, 1]).tolist()
                                                if minima else None)
            result["boundary_only_objects"] = sum(any(z["ambiguous"] for z in r["screen"])
                                                  and r not in matched for r in rows)
    return result


def screening(rows):
    result = {}
    for t in ("TP-FN", "FN-FN"):
        part = [r for r in rows if r["transition"] == t]
        result[t] = {k: stratum([r for r in part if r["sens"] == k]) for k in
                     ("B_only", "M_only", "both", "neither")}
        result[t]["sensitive"] = stratum([r for r in part if r["sens"] != "neither"])
        result[t]["all"] = stratum(part)
    cand = result["TP-FN"]["sensitive"]["strict"]
    q, states = cand["query_positions"], cand["signatures"]
    if q:
        result["later_only"] = dict(signature_reads=states, full_bank_bytes=states*1024*(4096+3)*4,
                                    query_bytes=q*4096*4, full_bank_dot_MAC=q*1024*4096,
                                    all_selected_queries=cand["objects"]*160,
                                    direct_availability="UNKNOWN")
    return result


def peak():
    if sys.platform != "win32":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t*7)]
    usage = Memory()
    usage.cb = ctypes.sizeof(usage)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(usage), usage.cb):
        return usage.peak
    return None


def status(exc, folder, scope):
    with (folder / "private.trace").open("a", encoding="utf8") as f:
        traceback.print_exc(file=f)
    missing = isinstance(exc, (OSError, KeyError))
    if isinstance(exc, KeyError):
        scope["missing_field"] = str(exc)
    elif isinstance(exc, OSError) and exc.filename:
        scope["missing_input"] = Path(exc.filename).name
    return "UNKNOWN" if missing else "INTEGRITY_FAILURE"


def run(args, audit, result):
    cov, reference, producers = local_contract()
    audit["pinned_producers_git_blob_sha256"] = producers
    rows, links, vendor = freeze(args, audit, cov)
    for p in SIZE:
        truth(p, args.r2, rows[p])
    result["scalar"] = scalar_results(rows, reference)
    audit["truth_projection"] = dict(groups=1515, historical_truth_file_binding="UNAVAILABLE")
    audit["D0.1"] = "PASS"
    result["bounds"], result["screen"] = {}, {}
    has_sensitive = any(r["transition"] == "TP-FN" and r["sens"] != "neither"
                        for rr in rows.values() for r in rr)
    for p, rr in rows.items():
        info = audit["products"][p] = {"D0.3": "SKIPPED"}
        n = len(rr)*5
        try:
            aa, size = arrays(args.r2, p, links[p])
            patches(rr, aa)
            result["bounds"][p] = bounds(rr)
            info.update(dict(files=3, bytes=size, payload=sum(a.nbytes for a in aa),
                             views=n, positions=n*784, selected=n*32, decisions=len(rr)))
            info["D0.2"] = "PASS"
        except Exception as exc:
            info["D0.2"] = status(exc, args.out, info)
            continue
        if not has_sensitive:
            info["D0.3"] = "NO_SCORE_SENSITIVE_NEW_FN"
            continue
        try:
            constants(args.source, vendor)
            screen(rr)
            result["screen"][p] = screening(rr)
            info["D0.3"] = "PASS"
        except Exception as exc:
            info["D0.3"] = status(exc, args.out, info)
    if len(result["bounds"]) == 2:
        tot = bounds(rows[P]+rows[S])
        check([sum(tot["table"][k].values()) for k in OUT] == [861, 438, 52, 164],
              "M totals")
        result["pooled_table"] = tot["table"]
        result["exposed_repairs"] = tot["exposed_repairs"]
    if len(result["screen"]) == 2:
        result["screen"]["combined"] = screening(rows[P]+rows[S])
    save(args.out / "joined.json", rows)


def main():
    start, cpu = time.perf_counter(), time.process_time()
    ap = argparse.ArgumentParser()
    for name in ["r2", "w3", "w4", "source", "out"]:
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    for k in vars(args):
        setattr(args, k, getattr(args, k).resolve())
    base = args.r2.parents[1]
    check(base.parts[-2:] == ("outputs", "research_abmg") and
          args.r2 == base/"m1w2_r1"/"20261216_01" and args.w3 == base/"m1w3"/"20261218_01"
          and args.w4.parent == base and args.w4.name.startswith("m1w4_r2_")
          and args.out.parent == base/"m1w5_d0" and args.source.name == SOURCE, "root allowlist")
    subprocess.run(["git", "check-ignore", "-q", str(args.out / "private.trace")],
                   cwd=base.parents[1], check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    identities = {f.name: sha(f.read_bytes().replace(b"\r\n", b"\n"))
                  for f in (ARCHIVE/"DIAGNOSTIC_SPEC.md", HERE/"diagnose.py", HERE/"test_diagnose.py")}
    save(args.out/"invocation.json", dict(argv=[sys.executable]+sys.argv, cwd=str(Path.cwd()),
                                         identities=identities, started=time.time()))
    audit = dict(identities_LF_sha256=identities, python=platform.python_version(),
                 numpy=np.__version__, OS=platform.system(), threads=1, products={})
    result = {}
    try:
        run(args, audit, result)
    except Exception as exc:
        audit["closeout" if "D0.1" in audit else "D0.1"] = status(exc, args.out, audit)
    save(args.out/"private_checks.json", LOG)
    audit.update(wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
                 peak_working_set_bytes=peak(), bound_private_file_bytes=sum(
                     v for k, v in BOUND.items() if Path(k).is_relative_to(base)
                     and not Path(k).is_relative_to(args.out) and Path(k) != args.source
                     and not Path(k).is_relative_to(ROOT)),
                 files_historically_byte_checked=sum(
                     Path(k).is_relative_to(base) and not Path(k).is_relative_to(args.out)
                     and Path(k) != args.source and not Path(k).is_relative_to(ROOT) for k in BOUND))
    save(args.out/"verification.json", audit)
    save(args.out/"aggregates.json", result)
    print(audit["D0.1"], audit["products"], audit.get("closeout", ""))


if __name__ == "__main__":
    main()
