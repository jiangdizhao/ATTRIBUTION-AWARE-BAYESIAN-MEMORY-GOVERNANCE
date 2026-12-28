"""Paired descriptive tables. Only invoked on verified scalar projections."""
from collections import Counter
from itertools import groupby
import math
import numpy as np

ARMS = ("B-cap", "B-mask-fixed")
SETS = ("BOTH_MATCH", "DEPLOYED", "MISMATCH", "UNKNOWN")
NAMES = ("normal", "defect")


def require(ok):
    if not ok:
        raise ValueError("aggregate reconciliation")


def mean(v):
    return math.fsum(v)/len(v) if len(v) else None


def summary(v):
    a = np.asarray(v, dtype=float)
    if len(a) < 5:
        return None
    return [float(a.mean()), *np.quantile(a, [.25, .5, .75]).tolist(),
            int((a > 0).sum()), int((a == 0).sum()), int((a < 0).sum())]


def stat(rows, fields):
    return {k: summary([x[k] for x in rows]) for k in fields}


def reference_stats(refs, indices):
    out = dict(n=len(indices), distinct=len(set(indices)))
    if len(set(indices)) < 5 or "z" not in refs[0][ARMS[0]]:
        return out
    keep = [refs[i] for i in indices]
    for k in ("P50", "P90", "P95", "P99", "Q", "r", "e", "h", "ties", "calE", "calR"):
        b, m = [np.array([r[a][k] for r in keep]) for a in ARMS]
        out[k] = [summary(b), summary(m), summary(m-b)]
    b, m = [np.array([r[a]["z"] for r in keep]) for a in ARMS]
    out["paired_keys"] = dict(n=int(b.size), difference=summary((m-b).ravel()),
                              state_mean_difference=summary((m-b).mean(axis=1)))
    for pct in (90, 95, 99):
        # Same keys above each arm's own descriptive order statistic, retaining ties.
        u, v = [x >= np.array([r[a]["P"+str(pct)] for r in keep])[:, None]
                for x, a in zip((b, m), ARMS)]
        out["membership"+str(pct)] = [int((u & v).sum()), int((u & ~v).sum()), int((v & ~u).sum())]
    return out


def clipping(refs, rows):
    result = {}
    for a, name in zip("BM", ARMS):
        counts = {}
        for direction in ("UP", "DOWN", "NONE"):
            ids = {i for i, r in enumerate(refs) if r[name]["direction"] == direction}
            rr = [x for x in rows if x["ref"] in ids]
            counts[direction] = dict(states=len(ids), groups=len(rr),
                                     changed=sum((x[a] >= x[a+"e"]) != (x[a] >= x[a+"r"]) for x in rr))
        counts["calibration_precision"] = (
            dict(rows=sum(len(r[name]["z"]) for r in refs),
                 changes=sum(abs(r[name]["edge"]) for r in refs),
                 FP32_minus_full=sum(r[name]["edge"] for r in refs),
                 tie_histogram=dict(Counter(r[name]["ties"] for r in refs)))
            if "z" in refs[0][name] else None)
        result[a] = counts
    return result


def ranks(rows):
    if len(rows) < 5 or "dR" not in rows[0]:
        return None
    mat = np.array([x["mat"] for x in rows], dtype=np.int64)
    low = mat[:, [3, 6, 7]].sum(axis=1)
    high = mat[:, [1, 2, 5]].sum(axis=1)
    sat = {}
    for a in "BM":
        ties = mat[:, [3,4,5] if a == "B" else [1,4,7]].sum(axis=1)
        sat[a] = dict(zero=sum(x["R"+a] == 0 for x in rows), one=sum(x["R"+a] == 1 for x in rows),
                      tie_objects=int((ties > 0).sum()), tie_comparisons=int(ties.sum()))
    both = (low > 0) & (high > 0)
    net = [x["RM2"] - x["RB2"] for x in rows]
    require(sum(net) == int((high-low+mat[:,2]-mat[:,6]).sum()))
    sat.update(both_zero=sum(x["RB"] == x["RM"] == 0 for x in rows),
               both_one=sum(x["RB"] == x["RM"] == 1 for x in rows),
               both_edges=sum(x["RB"] in (0, 1) and x["RM"] in (0, 1) for x in rows))
    return dict(comparisons=int(mat.sum()), matrix=mat.sum(axis=0).reshape(3,3).tolist(),
                up=int(high.sum()), down=int(low.sum()), up_objects=int((high > 0).sum()),
                down_objects=int((low > 0).sum()), two_way=int(both.sum()),
                cancelled=int((both & (np.array(net) == 0)).sum()), saturation=sat)


def measures(rr, refs, y):
    result = {}
    for a, name in zip("BM", ARMS):
        raw = [(x[a] >= x[a+"r"]) != y for x in rr]
        eff = [(x[a] >= x[a+"e"]) != y for x in rr]
        new = sum(v and not u for u, v in zip(raw, eff))
        fixed = sum(u and not v for u, v in zip(raw, eff))
        t = dict(raw=sum(raw), effective=sum(eff), new=new, fixed=fixed, changed=new+fixed,
                 clipped=sum(x[a+"clip"] for x in rr), raw_rate=mean(raw), effective_rate=mean(eff))
        if not y and len(set(x["ref"] for x in rr)) >= 5 and "dR" in rr[0]:
            for key, k in (("calR","raw"), ("calE","effective")):
                rate = mean([refs[x["ref"]][name][key] for x in rr])
                t[k+"_ref"] = rate
                t[k+"_gap"] = t[k+"_rate"]-rate
        result[a] = t
    b, m = result["B"], result["M"]
    dr = m["raw"]-b["raw"]
    de = m["effective"]-b["effective"]
    dh = (m["new"]-m["fixed"])-(b["new"]-b["fixed"])
    require(de == dr+dh)
    result["decomposition_pp"] = [100*x/len(rr) for x in (dr, dh, de)] if rr else None
    return result


def gap(rr):
    if not rr or "dR" not in rr[0]:
        return None
    means = [mean([x["dR"] for x in rr if x["y"] == y]) for y in (0,1)]
    return means[1]-means[0] if None not in means else None


def category(rr, refs, y):
    fields = "B M S0 dS dQ dr dh dmQ dmr dme Bmr Mmr Bme Mme base correction cross MQ Me Mh".split()
    if rr and "dR" in rr[0]:
        fields += "RB RM dR MP50 MP90 MP95 MP99".split()
    h = [x for x in rr if x["H"]]
    if len(set(x["ref"] for x in rr)) < 5:
        fields = [f for f in fields if f in ("B","M","S0","correction","dS","base","cross","RB","RM","dR")]
    out = dict(n=len(rr), errors=measures(rr, refs, y), stats=stat(rr, fields),
               rank=ranks(rr), H=dict(n=len(h), stats=stat(h, fields), rank=ranks(h)))
    for part, obj in [(rr, out), (h, out["H"])]:
        obj["by_block"] = [sum(x["block"] == j for x in part) for j in range(10)]
        obj["clip_B_M"] = [sum(x[a+"clip"] for x in part) for a in "BM"]
        obj["base_bins"] = [sum(v == j for v in
                                (int(x["base"] >= 0)+int(x["base"] >= .01)
                                 +int(x["base"] >= .02) for x in part)) for j in range(4)]
    return out


def block_summary(rows):
    out = []
    overall = gap(rows)
    for i in range(10):
        rr = [x for x in rows if x["block"] == i]
        counts = [sum(x["y"] == y for x in rr) for y in (0,1)]
        leave = gap([x for x in rows if x["block"] != i])
        g = gap(rr)
        out.append(dict(counts=counts, missing_class=min(counts)==0,
                        dR=[mean([x["dR"] for x in rr if x["y"] == y])
                            if counts[y] >= 5 and "dR" in rr[0] else None for y in (0,1)],
                        G=g if min(counts) >= 5 else None,
                        reverse=g is not None and g*overall < 0,
                        omit_G=leave if overall is not None and min(counts) >= 5 else None,
                        omit_loses_sign=leave is not None and overall is not None and leave*overall <= 0))
    return out


def compare(d, n):
    return int(d > n)+int(d >= n)


def segments(rows):
    # Split before class selection, including boundaries with an unchanged digest.
    def key(x):
        return x["ref"], x["state"], x["epoch"], x["scope"]
    valid, total, matrix = [], 0, np.zeros((3, 3), dtype=np.int64)
    for (_, _, _, label), group in groupby(rows, key):
        if label != "BOTH_MATCH":
            continue
        total += 1
        rr = list(group)
        normals, defects = [[x for x in rr if x["y"] == y] for y in (0,1)]
        if not normals or not defects:
            continue
        m = np.zeros_like(matrix)
        for u in defects:
            for v in normals:
                m[compare(u["B"], v["B"]), compare(u["M"], v["M"])] += 1
        matrix += m
        pairs = len(normals)*len(defects)
        require(pairs == int(m.sum()))
        b, a = int(m[1].sum()+2*m[2].sum()), int(m[:,1].sum()+2*m[:,2].sum())
        valid.append(dict(start=rr[0]["index"], stop=rr[-1]["index"], n=len(rr),
                          normal=len(normals), defect=len(defects), pairs=pairs,
                          A_B=b/(2*pairs), A_M=a/(2*pairs), dA=(a-b)/(2*pairs), G=gap(rr)))
    matched = [x for x in rows if x["scope"] == "BOTH_MATCH"]
    out = dict(segments=total, valid=len(valid), matched=len(matched),
               matrix=matrix.tolist(),
               directions=summary([x["dA"] for x in valid]))
    for k in ("normal", "defect", "n", "pairs"):
        out[k] = sum(x[k] for x in valid)
    for w in ("pairs", "equal"):
        weights = [x["pairs"] if w == "pairs" else 1 for x in valid]
        out[w] = {k: float(np.average([x[k] for x in valid], weights=weights))
                  if valid and valid[0][k] is not None else None for k in ("A_B","A_M","dA","G")}
    return out, valid


def aggregate(data):
    result, detail = {}, {}
    for p, source in data.items():
        rows, refs = source["rows"], source["refs"]
        seg, private = segments(rows)
        detail[p] = dict(segments=private, rows=rows)
        obj = result[p] = dict(segments=seg, clipping=clipping(refs, rows), scopes={})
        obj["state_equal"] = reference_stats(refs, list(range(len(refs))))
        for scope in SETS:
            rr = [x for x in rows if scope == "DEPLOYED" or x["scope"] == scope]
            tab = obj["scopes"][scope] = dict(n=len(rr), G=gap(rr) if len(rr) >= 5 else None)
            for y, name in enumerate(NAMES):
                part = [x for x in rr if x["y"] == y]
                tab[name] = category(part, refs, y)
                tab[name]["arm_status"] = {a: dict(Counter(x["match"+a] for x in part)) for a in "BM"}
            if rr:
                tab["blocks"] = block_summary(rr)
                tab["test_weight"] = reference_stats(refs, [x["ref"] for x in rr])
                tab["normal_weight"] = reference_stats(refs, [x["ref"] for x in rr if not x["y"]])
            if min(tab[k]["n"] for k in NAMES) < 5:
                tab["G"] = None
        require(sum(obj["scopes"][s]["n"] for s in SETS if s != "DEPLOYED") == len(rows))
    return result, detail
