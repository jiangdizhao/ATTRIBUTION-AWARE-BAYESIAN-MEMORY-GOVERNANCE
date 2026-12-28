"""W5-T v1. Offline scalar receipt and identity checks. No model or replay."""
import os
for thread_key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[thread_key] = "1"

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / "docs/research_preparation"
ARCH = DOC / "abmg_m1w5_t_archive"
BASE = "bcba283f267101763955892e24787da558e3d6a5"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(f):
    old = git("show", BASE + ":" + f.relative_to(ROOT).as_posix())
    if old != f.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("changed pinned file")
    return old


sys.path.insert(0, str(HERE.parent / "m1w5_d0"))
D0_CODE = pinned(HERE.parent / "m1w5_d0/diagnose.py")
import diagnose as d
from diagnose import B, M, P, S, check, canonical, save, selective

SIZE = {P: (758, 174, 114, 158), S: (757, 181, 112, 164)}
SCOPE = ("BOTH_MATCH", "DEPLOYED", "MISMATCH", "UNKNOWN")
LOG = []
original_read = d.read


def read(path, expected=None):
    raw = original_read(path, expected)
    LOG.append((str(path), len(raw), expected is not None))
    return raw


def contract():
    d0 = json.loads(pinned(d.ARCHIVE / "VERIFICATION.json"))
    check(digest(D0_CODE) == d0["identities_LF_sha256"]["diagnose.py"], "D0 code")
    for name, h in d0["pinned_producers_git_blob_sha256"].items():
        check(digest(pinned(HERE.parent / name)) == h, "producer pin")
    return json.loads(pinned(DOC / "abmg_m1w4_r2_archive/SAFE_STATE_COVERAGE.json"))


def views(root, arm, p, ref, source, objects):
    # D0 group verification with a narrower projection (no patch fields).
    n = SIZE[p][0]
    folder = root / p
    final = d.receipt(folder, "final_seal", ref["seal_sha256"] if arm == M else None)
    d.verify(final)
    check(final["product"] == p and final["status"] == "SEALED_COMPLETE"
          and final["group_count"] == n and final["view_count"] == n*5 and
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
    result, refs = [], []
    for i, (obj, seal) in enumerate(zip(objects, seals)):
        row = json.loads(seal)
        d.verify(row, "group_seal_sha256")
        refs.append(row["group_seal_sha256"])
        chunk = lines[i*width:(i+1)*width]
        check(row["product"] == p and row["group_index"] == i and row["group_id"] == obj["group_id"]
              and row["view_count"] == 5 and row["status"] == "SEALED_BEFORE_FEEDBACK" and
              digest(b"[" + b",".join(chunk) + b"]") == row["prediction_rows_sha256"], "group link")
        fields = {"product", "group_index", "group_id", "camera_id", "event_id", "cache_row",
                  "state_signature", "score", "c0_score"}
        if arm == M:
            check(row["arm_count"] == 4 and final["group_prediction_rows_contain_no_labels"],
                  "R2 group")
            for k in range(0, 20, 4):
                d.validate_order([selective(x, {"arm"})["arm"] for x in chunk[k:k+4]])
            chunk = chunk[3::4]
        else:
            check(row["prediction_rows_contain_no_labels"] and
                  row["state_signature"] == obj["score_source_state_signature"][B], "B group")
        result.append([selective(x, fields) for x in chunk])
    return final, result, refs


def raw_fields(data, wanted):
    # Structural slices of canonical JSON. No value decoding at this level.
    check(data[:1] == b"{" and data[-1:] == b"}", "canonical object")
    out = {}
    i = 1
    while i < len(data)-1:
        match = re.compile(rb'"((?:[^"\\]|\\.)*)":').match(data, i)
        check(match is not None, "canonical key")
        key = match.group(1)
        start = i = match.end()
        stack = []
        quoted = False
        while quoted or stack or data[i] not in b",}":
            c = data[i]
            if quoted and c == 92:
                i += 2
                continue
            if c == 34:
                quoted = not quoted
            elif not quoted:
                if c in (91, 123):
                    stack.append(c+2)
                if c in (93, 125):
                    check(stack.pop() == c, "bad container")
            i += 1
        if key in wanted:
            check(key not in out, "duplicate projection")
            out[key] = data[start:i]
        i += 1
    if set(out) != wanted:
        raise KeyError("state digest projection")
    return out


def event(line, arm):
    fields = {"group_index", "event_id"}
    if arm == B:
        return selective(line, fields | {"c1_state_sha256_before", "c1_state_sha256_after",
                                         "r2_group_seal_sha256", "bcap_group_seal_sha256"})
    evt = selective(line, fields)
    for key, data in raw_fields(line, {b"state_before", b"state_after"}).items():
        part = raw_fields(data, {b"normal", b"c1"})
        evt[key.decode()] = dict(normal=json.loads(part[b"normal"]),
                                 c1=selective(part[b"c1"], set(d.ORDER)))
    return evt


def triple(r, b):
    return [r["normal"], b, r["c1"][M]]


def grade(actual, target):
    labels = []
    for idx in (1, 2):
        required = [(actual[j], target[j]) for j in (0, idx)]
        labels.append("MISMATCH" if any(x and y and x != y for x, y in required)
                      else "UNKNOWN" if any(not x or not y for x, y in required) else "MATCH")
    return labels + ["MISMATCH" if "MISMATCH" in labels else
                     "UNKNOWN" if "UNKNOWN" in labels else "BOTH_MATCH"]


def states(p, objects, targets, events, rf, wf, links):
    revents, bevents = events
    check(len(revents) == len(bevents) == 113, "event count")
    prev = revents[0]["state_before"]
    bprev = wf["initial_c1_state_sha256"]
    check(triple(prev, bprev) == targets[0]["target"], "initial triple")
    registered = {x["group_index"]: x for x in targets[1:]}
    q = 0
    missing = []
    actual = []
    for i, o in enumerate(objects):
        sig = o["score_source_state_signature"]
        check(sig[B] == bprev and sig[M] == digest(canonical(prev)), "pre-feedback signature")
        actual.append((triple(prev, bprev), q))
        if q < 113 and revents[q]["group_index"] == i:
            r, b = revents[q], bevents[q]
            check(b["group_index"] == i and r["event_id"] == b["event_id"]
                  and b["event_id"] in o["view_event_ids"] and
                  b["r2_group_seal_sha256"] == links[0][i] and
                  b["bcap_group_seal_sha256"] == links[1][i], "event link")
            check(r["state_before"] == prev and b["c1_state_sha256_before"] == bprev,
                  "state continuity")
            prev, bprev = r["state_after"], b["c1_state_sha256_after"]
            current = triple(prev, bprev)
            q += 1
            if i in registered:
                check(registered[i]["target"] == current and registered[i]["query_count"] == q,
                      "post-trigger")
            else:
                missing.append(dict(start=i+1, changed=[u != v for u, v in zip(actual[-1][0], current)],
                                    next_event=revents[q]["group_index"]+1 if q < 113 else len(objects)))
        else:
            check(i not in registered, "trigger without event")
    check(q == 113 and prev["normal"] == rf["normal_final_sha256"] and
          prev["c1"] == rf["c1_final_sha256"] and bprev == wf["final_c1_state_sha256"]
          and len(missing) == 114-len(targets), "terminal link")
    return actual, missing


def fp(x):
    check(math.isfinite(x) and float(np.float32(x)) == x, "exact FP32")
    return x


def threshold(q, prior):
    raw = float(np.nextafter(np.float32(q), np.float32(np.inf)))
    e = raw if prior is None else float(np.clip(raw, prior-.01, prior+.01))
    return raw, e, "UP" if e > raw else "DOWN" if e < raw else "NONE"


def reference(x, arm, prior, values):
    u = x["arms"][arm]
    q = fp(u["order_statistic_score_Sk"])
    raw, e, direction = threshold(q, prior)
    check(u["threshold_raw_nextafter"] == raw and u["threshold_previous"] == prior
          and u["threshold_effective"] == e and u["clip_direction"] == direction
          and u["clip_magnitude"] == abs(e-raw), "threshold receipt")
    ref = dict(Q=q, r=raw, e=e, h=e-raw, direction=direction, ties=u["tie_count_at_Sk"])
    if values is not None:
        v = np.asarray(values, dtype=np.float32)
        n = len(v)
        ordered = np.sort(v)
        count = int((v >= np.float32(e)).sum())
        full = int((v.astype(float) >= e).sum())
        check(float(ordered[x["k_1based"]-1]) == q and int((v == q).sum()) == ref["ties"]
              and u["empirical_normal_exceedances"] == count and
              u["empirical_normal_exceedance_rate"] == count/n, "reference parity")
        ref.update({f"P{k}": float(ordered[(k*n+99)//100-1]) for k in (50, 90, 95, 99)})
        ref.update(cal32=count/n, calE=full/n, calR=float((v >= raw).sum())/n,
                   edge=count-full, z=values)
    return ref


def calibration_rows(w4, seal):
    fr = d.receipt(w4, "whitelist_freeze")
    wl = d.receipt(w4, "final_calibration_whitelist")
    check(fr["status"] == "FROZEN_PRE_SCORE" and digest(canonical(wl)) ==
          fr["final_private_whitelist_sha256"] == seal["private_whitelist_sha256"]
          and wl["schema"] == "abmg.m1w4_r2.private_final_calibration_whitelist.v1"
          and len(wl["groups"]) == 355, "whitelist pin")
    keys = {p: sorted(g["sample_key"] for g in wl["groups"] if g["product"] == p) for p in SIZE}
    raw = read(w4 / "calibration_scores.local-only.jsonl", seal["calibration_scores_sha256"])
    lines = raw.splitlines()
    check(len(lines) == 40108, "calibration total")
    idx = 0
    result = {}
    for p, (_, n, m, _) in SIZE.items():
        check(len(keys[p]) == len(set(keys[p])) == n, "keys")
        for k in range(m):
            vv = {a: [] for a in (B, M)}
            stamps = set()
            for key in keys[p]:
                z = json.loads(lines[idx])
                idx += 1
                check(z["product"] == p and z["state_index"] == k and z["sample_key"] == key
                      and set(z["object_scores"]) == set(z["view_scores"]) == {B, M}, "key binding")
                stamps.add((z["group_index"], z["query_count"]))
                for a in (B, M):
                    v = [fp(x) for x in z["view_scores"][a]]
                    check(len(v) == 5 and max(v) == z["object_scores"][a], "calibration maximum")
                    vv[a].append(max(v))
            result[p, k] = (stamps, vv)
    return result, keys


def make_refs(p, ts, st, calibration):
    _, n, m, rank = SIZE[p]
    check(rank == math.ceil(.9*(n+1)) and len(st) == len(ts) == m, "rank")
    refs = []
    for k, (x, y) in enumerate(zip(ts, st)):
        check(x["sample_count"] == n and x["k_1based"] == rank and x["alpha"] == .1,
              "registered n,k")
        target = [y[f+"_sha256"] for f in ("c0", "bcap_c1", "bmask_c1")]
        check(all(re.fullmatch("[a-f0-9]{64}", t) for t in target), "digest shape")
        vals = {B: None, M: None}
        if calibration is not None:
            stamps, vals = calibration[p, k]
            check(stamps == {(x["group_index"], x["query_count"])}, "reference clock")
        ref = dict(target=target, group_index=x["group_index"], query_count=x["query_count"])
        for a in (B, M):
            prior = refs[-1][a]["e"] if k else None
            ref[a] = reference(x, a, prior, vals[a])
        refs.append(ref)
    return refs


def rank_pair(b, m, zb, zm):
    mat = [0]*9
    for x, y in zip(zb, zm, strict=True):
        u, v = int(b > x)+int(b >= x), int(m > y)+int(m >= y)
        mat[u*3+v] += 1
    rb = sum((j//3)*c for j, c in enumerate(mat))
    rm = sum((j%3)*c for j, c in enumerate(mat))
    check(rm-rb == sum((j%3-j//3)*c for j, c in enumerate(mat)), "rank identity")
    return mat, rb, rm


def suppression(s0, sm, em):
    return s0 >= em and sm < em


def project(b, m, s0, ref):
    r = dict(S0=s0, B=b, M=m, dS=m-b)
    for a, alias, s in ((B, "B", b), (M, "M", m)):
        t = ref[a]
        check((s >= t["r"]) == (s > t["Q"]), "raw decision")
        for k in ("Q", "r", "e", "h"):
            r[alias+k] = t[k]
        for k in ("Q", "r", "e"):
            r[alias+"m"+k] = s-t[k]
        r[alias+"clip"] = t["h"] != 0
    for k in ("Q", "r", "e", "h", "mQ", "mr", "me"):
        r["d"+k] = r["M"+k]-r["B"+k]
    check(abs(r["dme"]-(r["dS"]-r["dr"]-r["dh"])) <= 1e-14, "margin")
    r.update(H=suppression(s0, m, r["Me"]), base=s0-r["Me"], correction=m-s0, cross=b-r["Me"])
    if "z" in ref[B]:
        mat, rb, rm = rank_pair(b, m, ref[B]["z"], ref[M]["z"])
        denom = 2*len(ref[B]["z"])
        r.update(mat=mat, RB2=rb, RM2=rm, RB=rb/denom, RM=rm/denom, dR=(rm-rb)/denom)
        for k in ("P50", "P90", "P95", "P99"):
            r["M"+k] = ref[M][k]
    return r


def prepare(base, w4, audit):
    cov = contract()
    objs, calendars, sources = d.w4_inputs(w4, cov, audit)
    seal = d.receipt(w4, "calibration_seal")
    st = d.receipt(w4, "state_recovery", seal["state_recovery_sha256"])["state_rows_local_only"]
    try:
        cal, keys = calibration_rows(w4, seal)
        audit["reference"] = dict(status="PASS", rows=40108, maxima=80216, keys=355)
    except (OSError, KeyError) as ex:
        audit["reference"] = dict(status="UNKNOWN", reason=type(ex).__name__)
        cal, keys = None, None
    r2, w3 = base/"m1w2_r1/20261216_01", base/"m1w3/20261218_01"
    rg, _ = d.chain(r2, M)
    wg, _ = d.chain(w3, B)
    data = {}
    for p, (n, _, _, _) in SIZE.items():
        group = [x for x in objs if x["product"] == p]
        check(len({o["group_id"] for o in group if o["group_id"]}) == n and
              len({e for o in group for e in o["view_event_ids"]}) == 5*n, "uniqueness")
        rf, mv, rs = views(r2, M, p, rg[p], sources[p], group)
        wf, bv, ws = views(w3, B, p, wg[p], sources[p], group)
        check(wf["r2_final_seal_sha256"] == rg[p]["seal_sha256"] and
              wf["r2_cache_manifest_sha256"] == rf["derived_cache_manifest_sha256"], "parent")
        ts, dates = calendars[p]
        refs = make_refs(p, ts, [s for s in st if s["product"] == p], cal)
        for t, start in zip(refs, dates):
            t["start"] = start
        identity = dict(status="PASS", paired_events=113, pre_signatures=2*n,
                        reference_triples=len(refs))
        try:
            ev = [[event(line, a) for line in read(folder/p/"feedback_updates.local-only.jsonl",
                                                   final["feedback_sha256"]).splitlines()]
                  for a, folder, final in ((M, r2, rf), (B, w3, wf))]
            actual, unrefreshed = states(p, group, refs, ev, rf, wf, (rs, ws))
        except (OSError, KeyError) as ex:
            identity = dict(status="UNKNOWN", reason=type(ex).__name__)
            actual, unrefreshed = [([None]*3, None)]*n, []
        blocks = [j for j, arr in enumerate(np.array_split(np.arange(n), 10)) for _ in arr]
        rows = []
        for i, o in enumerate(group):
            for a, v in ((B, bv[i]), (M, mv[i])):
                d.parity(o, v, a, i)
            check(all(x["c0_score"] == y["c0_score"] for x, y in zip(mv[i], bv[i])), "shared C0")
            s0 = max(fp(v["c0_score"]) for v in mv[i])
            j = d.effective(dates, i)
            ref = refs[j]
            check(o["threshold_source_state_index"] == j and
                  o["thresholds"] == {a: ref[a]["e"] for a in (B, M)}, "threshold source")
            b, m = (fp(o["object_scores"][a]) for a in (B, M))
            x = project(b, m, s0, ref)
            check(o["predictions"] == {B: int(b >= x["Be"]), M: int(m >= x["Me"])}, "prediction")
            state, epoch = actual[i]
            u, v, pair = grade(state, ref["target"])
            x.update(index=i, identity=o["group_id"], block=blocks[i], ref=j, epoch=epoch,
                     state=state, matchB=u, matchM=v, scope=pair)
            rows.append(x)
        missed = []
        for miss in unrefreshed:
            start = miss["start"]
            nxt = next((a for a in dates if a > start), n)
            end = miss["next_event"]
            missed.append(dict(changed_C0_B_M=miss["changed"], until_next_update=end-start,
                               until_refresh=nxt-start,
                               mismatch_until_next_update=sum(x["scope"] == "MISMATCH"
                                                              for x in rows[start:end]),
                               mismatch_until_refresh=sum(x["scope"] == "MISMATCH"
                                                          for x in rows[start:nxt])))
        audit[p] = dict(identity=identity, unrefreshed=missed, views_per_arm=5*n,
                        decisions=2*n, groups=n, group_seals=n*2,
                        states=len(refs), active=len(set(x["ref"] for x in rows)),
                        match_counts={k: dict(Counter(x[k] for x in rows))
                                      for k in ("matchB", "matchM", "scope")})
        data[p] = dict(rows=rows, refs=refs, keys=keys[p] if keys else None)
    return data


def lock_data(out, data, rules):
    path = out/"pretruth.json"
    with path.open("xb") as f:
        f.write(canonical(dict(data=data, rules=rules)))
        f.flush()
        os.fsync(f.fileno())
    h = digest(path.read_bytes())
    save(out/"seal.json", dict(status="FROZEN", sha256=h))
    return h


def unlock(out, expected):
    check(bool(expected), "unsealed")
    seal = json.loads((out/"seal.json").read_bytes())
    raw = (out/"pretruth.json").read_bytes()
    check(seal["status"] == "FROZEN" and seal["sha256"] == expected == digest(raw), "projection")
    return json.loads(raw)["data"]


def associate(out, h, base, audit):
    data = unlock(out, h)
    past = base / "m1w5_d0/20261228_02/private_checks.json"
    old = json.loads(read(past)) if past.is_file() else {}
    cross = 0
    for p, item in data.items():
        rows = item["rows"]
        path = base/"m1w2_r1/20261216_01"/p/"per_group_evaluation.local-only.json"
        raw = read(path)
        if str(path) in old:
            check(old[str(path)] == [digest(raw), len(raw)], "D0 truth consistency")
            cross += 1
        v = selective(raw, {"group_ids", "group_indices", "labels"})
        labels = v["labels"]
        check(v["group_ids"] == [x["identity"] for x in rows] and
              v["group_indices"] == list(range(len(rows))) and len(labels) == len(rows)
              and all(type(y) is int and y in (0, 1) for y in labels), "Binary identity")
        for x, y in zip(rows, labels):
            x["y"] = y
        tally = []
        for a in "BM":
            tally += [sum(x["y"] == y and (x[a] >= x[a+"e"]) != y for x in rows) for y in (0, 1)]
        counts = [labels.count(0), labels.count(1)] + tally + [
            sum(x["H"] and x["y"] == y for x in rows) for y in (0, 1)]
        check(counts == ([241,517,28,176,28,115,31,29] if p == P else
                         [249,508,32,57,24,49,22,16]), "W4 and H")
    allrows = data[P]["rows"] + data[S]["rows"]
    moves = Counter((x["y"], int(x["M"] >= x["Me"])) for x in allrows
                    if (x["B"] >= x["Be"]) != (x["M"] >= x["Me"]))
    check(moves == {(0,0):21, (1,1):84, (0,1):13, (1,0):15}, "D0 repairs")
    audit["outcomes"] = dict(status="PASS", D0_file_matches=cross,
                             original_file_seal="UNAVAILABLE", repairs=105, harms=28,
                             new_FN=15, new_FP=13, H_normal=53, H_defect=45)
    return data


def main():
    start, cpu = time.perf_counter(), time.process_time()
    ap = argparse.ArgumentParser()
    for k in ("base", "w4", "out"):
        ap.add_argument("--"+k, required=True, type=Path)
    args = ap.parse_args()
    base, w4, out = [x.resolve() for x in (args.base, args.w4, args.out)]
    check(base.parts[-2:] == ("outputs", "research_abmg") and out.parent == base/"m1w5_t"
          and w4.parent == base and w4.name.startswith("m1w4_r2_"), "roots")
    subprocess.run(["git", "check-ignore", "-q", str(out/"pretruth.json")],
                   cwd=base.parents[1], check=True)
    spec = ARCH/"DIAGNOSTIC_SPEC.md"
    hashes = {f.name: digest(f.read_bytes().replace(b"\r\n", b"\n"))
              for f in [HERE/"audit.py", HERE/"tables.py", HERE/"test_audit.py"]}
    text = spec.read_text(encoding="utf8")
    check(all(h in text for h in hashes.values()), "unlocked code")
    hashes["DIAGNOSTIC_SPEC.md"] = digest(text.encode())
    subprocess.run([sys.executable, "-B", str(HERE/"test_audit.py")], check=True)
    import tables
    out.mkdir(exist_ok=False, parents=True)
    started = datetime.now(timezone.utc).isoformat()
    save(out/"invocation.json", dict(argv=[sys.executable]+sys.argv, cwd=str(Path.cwd()),
                                     started=started, sha256=hashes))
    audit = dict(source=BASE, LF_sha256=hashes, started=started, python=platform.python_version(),
                 numpy=np.__version__, platform=platform.system(), math_threads=1, GPU=False,
                 synthetic="PASS", D0_code_sha256=digest(D0_CODE))
    d.read = read
    phase = "inputs"
    try:
        data = prepare(base, w4, audit)
        phase = "pretruth"
        h = lock_data(out, data, audit)
        phase = "Binary"
        data = associate(out, h, base, audit)
        audit["pretruth_seal"] = "PASS"
        phase = "aggregate"
        results, details = tables.aggregate(data)
        save(out/"details.json", details)
        save(out/"aggregates.json", results)
        audit["status"] = ("PASS" if audit["reference"]["status"] == "PASS" and
                           all(audit[p]["identity"]["status"] == "PASS" for p in SIZE) else "PARTIAL")
    except Exception as ex:
        (out/"failure.log").write_text(traceback.format_exc(), encoding="utf8")
        audit.update(status="UNKNOWN" if isinstance(ex, (OSError, KeyError)) else "INTEGRITY_FAILURE",
                     stage=phase, exception=type(ex).__name__)
    finally:
        save(out/"checks.json", dict(files=d.LOG, reads=LOG))
        inputs = [(k, n) for k, n, _ in LOG if Path(k).is_relative_to(base)]
        audit.update(cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-start,
                     peak_working_set=d.peak(), private_input_bytes=sum(n for _, n in inputs),
                     unique_input_bytes=sum(dict(inputs).values()), unique_inputs=len(dict(inputs)),
                     byte_checked_unique=sum(d.BOUND.values()))
        save(out/"verification.json", audit)
        print(audit["status"], phase)


if __name__ == "__main__":
    main()
