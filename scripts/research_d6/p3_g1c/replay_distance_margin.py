"""Exploratory G1C replay: nearest-class distance margin vs absolute G+C gate.

Private, output-local implementation. The stages are separate processes:
  stage-a -> calibrate -> predict-deval -> evaluate
Stage A has an audit hook that forbids annotation/evaluator file opens.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02"
OUT = DEFAULT_OUT
G1C = ROOT / "outputs/research_d6/p3_g1c/run_20261128_01"
G1A = ROOT / "outputs/research_d6/p3_g1a/run_20261121_01"
SNAP = G1C / "snapshot"
BASELINE = "08022731d63f1a68eb5489b41e3a3e6263691b3b"
STATES = {"present": 1, "absent_assessable": 0,
          "unobservable_or_uncertain": None, "not_applicable": None}


def need(value: bool, reason: str) -> None:
    if not value:
        raise RuntimeError(reason)


def resolve_output(value: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    candidate = candidate.resolve()
    allowed_root = (ROOT / "outputs/research_d6/p3_g1c").resolve()
    need(candidate != allowed_root and allowed_root in candidate.parents,
         "OUTPUT_MUST_BE_NEW_SUBDIRECTORY_OF_P3_G1C_OUTPUTS")
    need(G1C.resolve() not in candidate.parents and candidate != G1C.resolve(),
         "OUTPUT_MUST_NOT_OVERLAP_G1C_SOURCE_RUN")
    need(G1A.resolve() not in candidate.parents and candidate != G1A.resolve(),
         "OUTPUT_MUST_NOT_OVERLAP_G1A_SOURCE_RUN")
    return candidate


def check_paths() -> None:
    git = assert_baseline()
    inputs = {
        "g1c_stage_a": G1C / "stage_a_predictions.csv",
        "g1c_stage_a_seal": G1C / "stage_a_seal.json",
        "g1c_snapshot_manifest": SNAP / "snapshot_manifest.json",
        "g1c_g1a_roles": SNAP / "source_g1a/development_roles.csv",
        "g1c_anchor_features": SNAP / "source_g1a/history/anchor_features.npz",
        "g1c_old_x_anchor_tape": SNAP / "source_x_replay/event_anchors.csv",
        "g1c_dcal_queue": SNAP / "source_g1b/annotation_queue.csv",
        "g1c_dcal_first_labels": SNAP / "source_g1b/D-cal/annotations.csv",
        "g1c_old_gc_calibration": G1C / "calibration_r2/dcal_thresholds.json",
        "g1c_deval_labels_after_seal": G1C / "evaluation_r4/item_evaluation.csv",
        "g1a_retry_feature_manifest": G1A / "feature_manifest_retry_01.csv",
        "g1a_dinov2_feature_cache": G1A / "dinov2/items",
    }
    missing = [name for name, path in inputs.items() if not path.exists()]
    print(json.dumps({"repository_root": str(ROOT), "script": str(Path(__file__).resolve()),
                      "branch": git["branch"], "head": git["head"], "g1c_baseline_ancestor": git["g1c_baseline"],
                      "output_directory": str(OUT), "output_exists": OUT.exists(),
                      "inputs": {name: {"path": str(path), "exists": path.exists()}
                                 for name, path in inputs.items()},
                      "status": "PASS" if not missing else "MISSING_INPUTS",
                      "missing": missing}, ensure_ascii=False, indent=2))
    need(not missing, "REQUIRED_LOCAL_PRIOR_ARTIFACTS_MISSING")


def restrict_output_acl(path: Path) -> None:
    if os.name != "nt":
        raise RuntimeError("WINDOWS_OUTPUT_ACL_REQUIRED")
    user = subprocess.check_output(["whoami"], text=True).strip()
    args = ["icacls", str(path), "/inheritance:r", "/grant:r",
            f"{user}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F"]
    if subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        raise RuntimeError("OUTPUT_ACL_SETUP_FAILED")


def prepare_output(stage: str) -> None:
    if stage == "stage-a":
        if OUT.exists():
            need(OUT.is_dir() and not any(OUT.iterdir()), "REFUSE_NONEMPTY_OUTPUT_DIRECTORY")
        else:
            OUT.mkdir(parents=True, exist_ok=False)
        restrict_output_acl(OUT)
    else:
        need(OUT.is_dir(), "OUTPUT_DIRECTORY_NOT_INITIALIZED_BY_STAGE_A")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> str:
    if path.exists():
        raise FileExistsError(f"REFUSE_OVERWRITE:{path.name}")
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def write_json(path: Path, obj: dict) -> str:
    if path.exists():
        raise FileExistsError(f"REFUSE_OVERWRITE:{path.name}")
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return sha(path)


def install_open_deny(denied: tuple[str, ...]) -> None:
    tokens = tuple(x.lower().replace("\\", "/") for x in denied)
    def hook(event, args):
        if event != "open" or not args:
            return
        path = str(args[0]).lower().replace("\\", "/")
        if any(token in path for token in tokens):
            raise PermissionError("STAGE_INPUT_BOUNDARY:" + ",".join(t for t in tokens if t in path))
    sys.addaudithook(hook)


def assert_baseline() -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", BASELINE, head], cwd=ROOT).returncode == 0
    need(ancestor, "REQUESTED_G1C_BASELINE_NOT_ANCESTOR_OF_HEAD")
    need(branch == "stage3-eg-famar-execution", "UNEXPECTED_BRANCH")
    return {"head": head, "branch": branch, "g1c_baseline": BASELINE}


def stage_a() -> dict:
    install_open_deny(("source_g1b/", "evaluation_r4/", "annotations.csv",
                       "annotation_queue.csv", "annotation_corrections.jsonl"))
    git = assert_baseline()
    source_stage = G1C / "stage_a_predictions.csv"
    source_seal = G1C / "stage_a_seal.json"
    stage_seal = read_json(source_seal)
    need(stage_seal.get("status") == "SEALED_LABEL_FREE_PREDICTIONS", "G1C_STAGE_A_NOT_SEALED")
    need(sha(source_stage) == stage_seal.get("stage_a_prediction_sha256"), "G1C_STAGE_A_SHA_MISMATCH")

    roles_path = SNAP / "source_g1a/development_roles.csv"
    manifest_path = G1A / "feature_manifest_retry_01.csv"
    anchor_path = SNAP / "source_g1a/history/anchor_features.npz"
    x_path = SNAP / "source_x_replay/event_anchors.csv"
    snap_manifest_path = SNAP / "snapshot_manifest.json"
    snap_manifest = read_json(snap_manifest_path)
    for rel, path in (("source_g1a/development_roles.csv", roles_path),
                      ("source_g1a/history/anchor_features.npz", anchor_path),
                      ("source_x_replay/event_anchors.csv", x_path)):
        need(sha(path) == snap_manifest["files"][rel]["sha256"], "G1C_SNAPSHOT_SHA_MISMATCH:" + rel)
    need(sha(roles_path) == stage_seal["roles_sha256"], "G1A_ROLE_SHA_MISMATCH")
    need(sha(anchor_path) == stage_seal["anchor_feature_archive_sha256"], "ANCHOR_FEATURE_SHA_MISMATCH")

    roles = read_csv(roles_path)
    features_manifest = read_csv(manifest_path)
    stage_rows = read_csv(source_stage)
    need(len(roles) == 120 and len(stage_rows) == 120, "SELECTED_120_CARDINALITY")
    need(len({r["opaque_image_id"] for r in roles}) == 120, "DUPLICATE_ROLE_IMAGE_ID")
    need(len({r["opaque_image_id"] for r in stage_rows}) == 120, "DUPLICATE_STAGE_A_IMAGE_ID")
    need(len(features_manifest) == 216 and len({r["opaque_image_id"] for r in features_manifest}) == 216,
         "G1A_RETRY_FEATURE_MANIFEST_INVALID")
    fmap = {r["opaque_image_id"]: r for r in features_manifest}
    stage_by_id = {r["opaque_image_id"]: r for r in stage_rows}
    role_by_id = {r["opaque_image_id"]: r for r in roles}
    need(set(stage_by_id) == set(role_by_id), "STAGE_ROLE_SET_MISMATCH")
    need(set(stage_by_id).issubset(fmap), "SELECTED_G1A_FEATURE_MISSING")

    # The G1A implementation is the source of the exact frozen G-Mean and tie rule.
    g1a_code = ROOT / "scripts/research_d6/p3_g1a"
    sys.path.insert(0, str(g1a_code))
    from select_stress import checked_feature
    from stress_core import cosine_distance, unit_mean

    events = [r for r in read_csv(x_path) if r["protocol"] == "X"]
    events.sort(key=lambda r: int(r["event_index"]))
    need(len(events) == 12 and [int(r["event_index"]) for r in events] == list(range(1, 13)),
         "OLD_X_EVENT_ORDER_INVALID")
    anchors = [r for r in events if r["write_anchor"] == "1"]
    need(len(anchors) == 5 and len({r["image_id"] for r in anchors}) == 5, "HISTORICAL_ANCHOR_COUNT_INVALID")
    need(sum(int(r["label"]) == 1 for r in anchors) == 2 and sum(int(r["label"]) == 0 for r in anchors) == 3,
         "HISTORICAL_ANCHOR_LABEL_COUNTS_INVALID")
    with np.load(anchor_path, allow_pickle=False) as z:
        anchor_ids = [str(x) for x in z["image_ids"].tolist()]
        anchor_events = [int(x) for x in z["event_indices"].tolist()]
        anchor_patches = z["patches"].copy()
        anchor_masks = z["masks"].copy()
    expected_pairs = sorted((r["image_id"], int(r["event_index"])) for r in anchors)
    need(sorted(zip(anchor_ids, anchor_events)) == expected_pairs, "ANCHOR_ARRAY_TAPE_IDENTITY_MISMATCH")
    event_by_id = {r["image_id"]: r for r in anchors}
    anchor_global = {}
    anchor_rows = []
    for image_id, event, patches, mask in zip(anchor_ids, anchor_events, anchor_patches, anchor_masks):
        glob = unit_mean(patches, mask)
        row = event_by_id[image_id]
        anchor_global[image_id] = glob
        anchor_rows.append({"image_id": image_id, "event_index": int(event), "label": int(row["label"]),
                            "global": glob})
    need(set(r["image_id"] for r in anchor_rows).isdisjoint(stage_by_id), "ANCHOR_SELF_MATCH_IN_QUERY_SET")

    # Validate/read only the selected cached feature arrays; never open source images.
    query_global = {}
    for image_id in stage_by_id:
        f = checked_feature(G1A, image_id, fmap[image_id])
        query_global[image_id] = f["global"]

    role_rows, score_rows, matrix_rows = [], [], []
    for image_id, source in stage_by_id.items():
        role = role_by_id[image_id]
        for key in ("opaque_group_id", "product_slot", "study_role", "candidate_kind", "view"):
            need(source[key] == role[key], "STAGE_ROLE_METADATA_MISMATCH:" + key)
        distances = []
        for anchor in anchor_rows:
            dist = cosine_distance(query_global[image_id], anchor["global"])
            distances.append((dist, anchor["event_index"], anchor["image_id"], anchor["label"]))
            matrix_rows.append({"opaque_image_id": image_id, "anchor_id": anchor["image_id"],
                                "anchor_event": anchor["event_index"], "anchor_label": anchor["label"],
                                "global_cosine_distance": dist})
        nearest = min(distances, key=lambda x: (x[0], x[1], x[2]))
        positives = min((x for x in distances if x[3] == 1), key=lambda x: (x[0], x[1], x[2]))
        negatives = min((x for x in distances if x[3] == 0), key=lambda x: (x[0], x[1], x[2]))
        gd = float(source["g_distance"])
        agrees = (nearest[2] == source["g_anchor_id"]
                  and nearest[3] == int(source["g_anchor_label"])
                  and abs(nearest[0] - gd) <= 1e-12)
        need(agrees, "RECOMPUTED_G_NEAREST_ANCHOR_DIFFERS_FROM_G1C_STAGE_A")
        conf = int(source["g_confidence_gate_pass"])
        need(conf == int(abs(float(source["h12_logit"])) <= float(stage_seal["confidence_gate_abs_h_logit_median"])),
             "FROZEN_CONFIDENCE_GATE_MISMATCH")
        row = {"opaque_image_id": image_id, "opaque_group_id": role["opaque_group_id"],
               "product_slot": role["product_slot"], "study_role": role["study_role"],
               "candidate_kind": role["candidate_kind"], "view": role["view"],
               "h12_logit": float(source["h12_logit"]), "h12_prediction": int(source["h12_prediction"]),
               "nearest_anchor_id": nearest[2], "nearest_anchor_event": nearest[1],
               "nearest_anchor_label": nearest[3], "nearest_anchor_distance": nearest[0],
               "distance_positive_nearest": positives[0], "positive_anchor_id": positives[2],
               "distance_negative_nearest": negatives[0], "negative_anchor_id": negatives[2],
               "distance_margin": abs(positives[0] - negatives[0]), "confidence_pass": conf}
        score_rows.append(row)
    need(len(score_rows) == 120 and len(matrix_rows) == 600, "ALL_ANCHOR_DISTANCE_CARDINALITY")
    write_csv(OUT / "all_anchor_distances.csv", matrix_rows)
    scores_sha = write_csv(OUT / "unlabeled_distance_margin.csv", score_rows)
    seal = {"schema": "lp.d6.p3.g1c.margin-replay.stage-a.v1", "status": "SEALED_LABEL_FREE_DISTANCES",
            "baseline_head": git["head"], "branch": git["branch"], "selected_views": len(score_rows),
            "all_anchor_pairs": len(matrix_rows), "historical_anchors": len(anchor_rows),
            "anchor_positive": 2, "anchor_negative": 3,
            "nearest_anchor_identity_distance_matches_g1c_stage_a": True,
            "confidence_gate_cutoff": float(stage_seal["confidence_gate_abs_h_logit_median"]),
            "g1c_stage_a_sha256": sha(source_stage), "g1c_stage_a_seal_sha256": sha(source_seal),
            "g1a_roles_sha256": sha(roles_path), "g1a_feature_manifest_retry_sha256": sha(manifest_path),
            "g1c_snapshot_manifest_sha256": sha(snap_manifest_path),
            "anchor_feature_archive_sha256": sha(anchor_path), "old_x_event_tape_sha256": sha(x_path),
            "unlabeled_distance_margin_sha256": scores_sha,
            "all_anchor_distances_sha256": sha(OUT / "all_anchor_distances.csv"),
            "target_attribute_labels_read": False, "official_types_read": False,
            "images_or_masks_opened": False, "features_reextracted": False, "gpu_used": False}
    write_json(OUT / "stage_a_seal.json", seal)
    print(json.dumps({k: seal[k] for k in ("status", "selected_views", "all_anchor_pairs", "historical_anchors",
        "nearest_anchor_identity_distance_matches_g1c_stage_a", "unlabeled_distance_margin_sha256")}, indent=2))
    return seal


def group_rates(rows: list[dict], pred_key: str) -> tuple[float | None, float | None, dict]:
    by_product: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["y"] in (0, 1):
            by_product[row["product"]][row["opaque_group_id"]].append(row)
    details = {}
    for product, groups in by_product.items():
        repair_rates, harm_rates, gd = [], [], {}
        for group, values in groups.items():
            h_wrong = [r for r in values if r["h12_prediction"] != r["y"]]
            h_right = [r for r in values if r["h12_prediction"] == r["y"]]
            repaired = sum(r[pred_key] == r["y"] and r["h12_prediction"] != r["y"] for r in values)
            harmed = sum(r[pred_key] != r["y"] and r["h12_prediction"] == r["y"] for r in values)
            rr = repaired / len(h_wrong) if h_wrong else None
            hr = harmed / len(h_right) if h_right else None
            if rr is not None: repair_rates.append(rr)
            if hr is not None: harm_rates.append(hr)
            gd[group] = {"h_wrong": len(h_wrong), "h_correct": len(h_right),
                         "repaired": repaired, "harmed": harmed,
                         "repair_rate": rr, "harm_rate": hr}
        details[product] = {"repair_rate": sum(repair_rates) / len(repair_rates) if repair_rates else None,
                           "harm_rate": sum(harm_rates) / len(harm_rates) if harm_rates else None,
                           "repair_groups": len(repair_rates), "harm_groups": len(harm_rates), "groups": gd}
    pr = [x["repair_rate"] for x in details.values() if x["repair_rate"] is not None]
    ph = [x["harm_rate"] for x in details.values() if x["harm_rate"] is not None]
    return (sum(pr) / len(pr) if pr else None, sum(ph) / len(ph) if ph else None, details)


def calibrated_predictions(rows: list[dict], tau: float | None, pred_key: str) -> list[dict]:
    result = []
    for row in rows:
        use = tau is not None and row["confidence_pass"] == 1 and row["distance_margin"] >= tau
        result.append({**row, pred_key: int(row["nearest_anchor_label"]) if use else int(row["h12_prediction"])})
    return result


def calibrate() -> dict:
    install_open_deny(("source_g1b/d-eval/", "evaluation_r4/", "item_evaluation.csv"))
    git = assert_baseline()
    stage_seal = read_json(OUT / "stage_a_seal.json")
    stage_a_path = OUT / "unlabeled_distance_margin.csv"
    need(stage_seal.get("status") == "SEALED_LABEL_FREE_DISTANCES" and sha(stage_a_path) == stage_seal["unlabeled_distance_margin_sha256"],
         "NEW_STAGE_A_SEAL_INVALID")
    snap_manifest = read_json(SNAP / "snapshot_manifest.json")
    queue_path = SNAP / "source_g1b/annotation_queue.csv"
    ann_path = SNAP / "source_g1b/D-cal/annotations.csv"
    for rel, path in (("source_g1b/annotation_queue.csv", queue_path),
                      ("source_g1b/D-cal/annotations.csv", ann_path)):
        need(sha(path) == snap_manifest["files"][rel]["sha256"], "DCAL_SNAPSHOT_HASH_MISMATCH:" + rel)
    queue = read_csv(queue_path)
    first = {r["opaque_image_id"]: r for r in queue
             if r["presentation_kind"] == "FIRST" and r["study_role"] == "P3_G1A_D_CAL"}
    need(len(first) == 40 and len(first) == len(set(first)), "DCAL_FIRST_CARDINALITY")
    annotations = read_csv(ann_path)
    ann_by_pid = {r["presentation_id"]: r for r in annotations}
    need(len(ann_by_pid) == len(annotations), "DUPLICATE_DCAL_PRESENTATION_ID")
    dist_rows = read_csv(stage_a_path)
    by_id = {r["opaque_image_id"]: r for r in dist_rows}
    cal_rows = []
    for image_id, q in first.items():
        ann = ann_by_pid.get(q["presentation_id"])
        need(ann is not None and ann["opaque_image_id"] == image_id
             and ann["opaque_group_id"] == q["opaque_group_id"]
             and ann["study_role"] == q["study_role"], "DCAL_FIRST_JOIN_MISMATCH")
        need(image_id in by_id, "DCAL_STAGE_A_IMAGE_MISSING")
        src = by_id[image_id]
        need(src["study_role"] == "P3_G1A_D_CAL" and src["opaque_group_id"] == ann["opaque_group_id"],
             "DCAL_ROLE_IDENTITY_MISMATCH")
        state = ann["attribute_state"]
        need(state in STATES, "DCAL_STATE_INVALID")
        cal_rows.append({**src, "product": ann["product"], "state": state, "y": STATES[state],
                         "h12_prediction": int(src["h12_prediction"]),
                         "nearest_anchor_label": int(src["nearest_anchor_label"]),
                         "nearest_anchor_distance": float(src["nearest_anchor_distance"]),
                         "distance_margin": float(src["distance_margin"]),
                         "confidence_pass": int(src["confidence_pass"])})
    need(len({r["opaque_image_id"] for r in cal_rows}) == 40, "DCAL_UNIQUE_IMAGE_COUNT")
    products = sorted({r["product"] for r in cal_rows})
    support = {}
    for product in products:
        items = [r for r in cal_rows if r["product"] == product]
        binary = [r for r in items if r["y"] in (0, 1)]
        counts = Counter(r["state"] for r in items)
        support[product] = {"views": len(items), "groups": len({r["opaque_group_id"] for r in items}),
                            "states": dict(counts), "binary": len(binary),
                            "present": sum(r["y"] == 1 for r in binary),
                            "absent": sum(r["y"] == 0 for r in binary),
                            "h12_wrong": sum(r["h12_prediction"] != r["y"] for r in binary),
                            "h12_correct": sum(r["h12_prediction"] == r["y"] for r in binary)}
    support_ready = len(products) == 2 and all(v["present"] and v["absent"] and v["h12_wrong"] and v["h12_correct"] for v in support.values())
    need(support_ready, "DCAL_SUPPORT_UNIDENTIFIABLE")

    candidate_taus = [None] + sorted({float(r["distance_margin"]) for r in cal_rows if r["y"] in (0, 1)})
    candidates = []
    for tau in candidate_taus:
        pred = calibrated_predictions(cal_rows, tau, "new_prediction")
        repair, harm, details = group_rates(pred, "new_prediction")
        eligible = harm is not None and harm <= 0.05 + 1e-12
        candidates.append({"tau": tau, "repair": repair, "harm": harm, "eligible": eligible,
                           "product_details": details})
    eligible = [c for c in candidates if c["eligible"] and c["repair"] is not None]
    positive = [c for c in eligible if c["repair"] > 0.0]
    if not positive:
        chosen = next(c for c in eligible if c["tau"] is None)
        threshold_kind = "NEVER_REUSE"
    else:
        chosen = sorted(positive, key=lambda c: (-c["repair"], c["harm"], -c["tau"]))[0]
        threshold_kind = "FINITE"
    old_threshold_path = G1C / "calibration_r2/dcal_thresholds.json"
    old_stage_b_seal = read_json(G1C / "stage_b_seal.json")
    need(sha(old_threshold_path) == old_stage_b_seal["dcal_threshold_sha256"], "ARCHIVED_GC_CALIBRATION_SHA_MISMATCH")
    old_cal = read_json(old_threshold_path)
    old_gc = old_cal["arm_thresholds"]["G+C"]
    need(old_gc["status"] == "CALIBRATED" and old_gc["threshold_kind"] == "FINITE", "OLD_GC_THRESHOLD_NOT_FINITE")

    joined_path = OUT / "dcal_first_join.csv"
    dcal_fields = ["opaque_image_id", "opaque_group_id", "product", "study_role", "candidate_kind", "state", "y",
                   "h12_prediction", "nearest_anchor_id", "nearest_anchor_label", "nearest_anchor_distance",
                   "distance_positive_nearest", "distance_negative_nearest", "distance_margin", "confidence_pass"]
    write_csv(joined_path, [{k: r[k] for k in dcal_fields} for r in cal_rows], dcal_fields)
    cand_rows = []
    for c in candidates:
        cand_rows.append({"threshold_kind": "NEVER_REUSE" if c["tau"] is None else "FINITE",
                          "tau": "" if c["tau"] is None else c["tau"],
                          "product_equal_repair": c["repair"], "product_equal_harm": c["harm"],
                          "harm_le_0_05": int(c["eligible"]),
                          "selected": int(c is chosen)})
    cand_sha = write_csv(OUT / "dcal_threshold_candidates.csv", cand_rows)
    result = {"schema": "lp.d6.p3.g1c.margin-replay.calibration.v1", "status": "CALIBRATED",
              "rule": "reuse original global nearest anchor iff original confidence gate passes and abs(d_P-d_A)>=tau",
              "threshold_kind": threshold_kind, "tau": chosen["tau"],
              "calibration_objective": "maximize product-equal repair; product-equal harm<=0.05; then lower harm; then larger tau",
              "within_product_aggregation": "equal mean across registered groups with defined rate",
              "dcal_unique_views": len(cal_rows), "dcal_binary_views": sum(r["y"] in (0, 1) for r in cal_rows),
              "dcal_products": support, "chosen_product_equal_repair": chosen["repair"],
              "chosen_product_equal_harm": chosen["harm"], "candidate_count": len(candidates),
              "candidate_csv_sha256": cand_sha, "dcal_first_join_sha256": sha(joined_path),
              "dcal_annotation_sha256": sha(ann_path), "dcal_queue_sha256": sha(queue_path),
              "snapshot_manifest_sha256": sha(SNAP / "snapshot_manifest.json"),
              "stage_a_prediction_sha256": stage_seal["unlabeled_distance_margin_sha256"],
              "old_gc_threshold_kind": old_gc["threshold_kind"], "old_gc_threshold": old_gc["threshold"],
              "old_gc_calibration_sha256": sha(old_threshold_path),
              "d_eval_annotation_or_evaluator_file_opened": False, "official_types_read": False}
    result_sha = write_json(OUT / "dcal_calibration.json", result)
    cal_seal = {"status": "SEALED_DCAL_MARGIN_THRESHOLD", "calibration_sha256": result_sha,
                "candidate_csv_sha256": cand_sha, "dcal_join_sha256": sha(joined_path),
                "dcal_labels_opened_after_stage_a_seal": True, "d_eval_labels_opened": False,
                "chosen_tau": chosen["tau"], "threshold_kind": threshold_kind}
    write_json(OUT / "dcal_seal.json", cal_seal)
    print(json.dumps({k: result[k] for k in ("status", "threshold_kind", "tau", "chosen_product_equal_repair",
        "chosen_product_equal_harm", "candidate_count", "dcal_products", "old_gc_threshold")}, indent=2))
    return result


def predict_deval() -> dict:
    install_open_deny(("source_g1b/", "evaluation_r4/", "annotations.csv", "item_evaluation.csv", "/d-cal/", "/d-eval/"))
    git = assert_baseline()
    stage_seal = read_json(OUT / "stage_a_seal.json")
    cal_seal = read_json(OUT / "dcal_seal.json")
    cal_path = OUT / "dcal_calibration.json"
    calibration = read_json(cal_path)
    need(stage_seal.get("status") == "SEALED_LABEL_FREE_DISTANCES", "PREDICTION_WITHOUT_STAGE_A_SEAL")
    need(cal_seal.get("status") == "SEALED_DCAL_MARGIN_THRESHOLD" and sha(cal_path) == cal_seal["calibration_sha256"],
         "PREDICTION_WITHOUT_DCAL_SEAL")
    rows = read_csv(OUT / "unlabeled_distance_margin.csv")
    deval = [r for r in rows if r["study_role"] == "P3_G1A_D_EVAL"]
    need(len(deval) == 80 and len({r["opaque_image_id"] for r in deval}) == 80, "DEVAL_VIEW_COUNT_INVALID")
    old_tau = float(calibration["old_gc_threshold"])
    new_tau = calibration["tau"]
    new_tau = None if new_tau is None else float(new_tau)
    out_rows = []
    for r in deval:
        h, anchor = int(r["h12_prediction"]), int(r["nearest_anchor_label"])
        conf = int(r["confidence_pass"])
        old_reuse = conf == 1 and float(r["nearest_anchor_distance"]) <= old_tau
        new_reuse = new_tau is not None and conf == 1 and float(r["distance_margin"]) >= new_tau
        out_rows.append({"opaque_image_id": r["opaque_image_id"], "opaque_group_id": r["opaque_group_id"],
                         "product_slot": r["product_slot"], "study_role": r["study_role"],
                         "candidate_kind": r["candidate_kind"], "view": r["view"],
                         "h12_prediction": h, "nearest_anchor_id": r["nearest_anchor_id"],
                         "nearest_anchor_label": anchor, "nearest_anchor_distance": float(r["nearest_anchor_distance"]),
                         "distance_positive_nearest": float(r["distance_positive_nearest"]),
                         "distance_negative_nearest": float(r["distance_negative_nearest"]),
                         "distance_margin": float(r["distance_margin"]), "confidence_pass": conf,
                         "old_gc_reuse": int(old_reuse), "old_gc_prediction": anchor if old_reuse else h,
                         "new_margin_reuse": int(new_reuse), "new_margin_prediction": anchor if new_reuse else h,
                         "old_gc_reason": "reused" if old_reuse else "confidence_rejected" if not conf else "distance_rejected",
                         "new_margin_reason": "reused" if new_reuse else "never_reuse_calibration" if new_tau is None else "confidence_rejected" if not conf else "margin_rejected"})
    pred_path = OUT / "deval_predictions.csv"
    pred_sha = write_csv(pred_path, out_rows)
    seal = {"schema": "lp.d6.p3.g1c.margin-replay.stage-b.v1", "status": "SEALED_LABEL_FREE_DEVAL_PREDICTIONS",
            "baseline_head": git["head"], "prediction_count": len(out_rows),
            "stage_a_seal_sha256": sha(OUT / "stage_a_seal.json"), "stage_a_scores_sha256": sha(OUT / "unlabeled_distance_margin.csv"),
            "dcal_seal_sha256": sha(OUT / "dcal_seal.json"), "dcal_calibration_sha256": sha(cal_path),
            "old_gc_threshold": old_tau, "new_tau": new_tau, "prediction_sha256": pred_sha,
            "d_eval_labels_read": False, "official_types_read": False}
    seal_sha = write_json(OUT / "deval_prediction_seal.json", seal)
    print(json.dumps({"status": seal["status"], "prediction_count": len(out_rows),
                      "old_gc_reuse": sum(r["old_gc_reuse"] for r in out_rows),
                      "new_margin_reuse": sum(r["new_margin_reuse"] for r in out_rows),
                      "prediction_sha256": pred_sha, "seal_sha256": seal_sha}, indent=2))
    return seal


def confusion_metrics(rows: list[dict], pred_key: str) -> dict:
    tp = sum(r["y"] == 1 and r[pred_key] == 1 for r in rows)
    tn = sum(r["y"] == 0 and r[pred_key] == 0 for r in rows)
    fp = sum(r["y"] == 0 and r[pred_key] == 1 for r in rows)
    fn = sum(r["y"] == 1 and r[pred_key] == 0 for r in rows)
    ba = ((tp / (tp + fn)) + (tn / (tn + fp))) / 2 if tp + fn and tn + fp else None
    return {"n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn, "ba": ba}


def change_counts(rows: list[dict], pred_key: str) -> dict:
    repair = [r for r in rows if r["h12_prediction"] != r["y"] and r[pred_key] == r["y"]]
    harm = [r for r in rows if r["h12_prediction"] == r["y"] and r[pred_key] != r["y"]]
    return {"repairs": len(repair), "repair_groups": len({r["opaque_group_id"] for r in repair}),
            "harms": len(harm), "harm_groups": len({r["opaque_group_id"] for r in harm}),
            "net_correct": len(repair) - len(harm)}


def evaluate() -> dict:
    assert_baseline()
    seal_path = OUT / "deval_prediction_seal.json"
    pred_path = OUT / "deval_predictions.csv"
    seal = read_json(seal_path)
    need(seal.get("status") == "SEALED_LABEL_FREE_DEVAL_PREDICTIONS" and sha(pred_path) == seal["prediction_sha256"],
         "EVALUATOR_PREDICTION_SEAL_INVALID")
    # This is the first process in this replay that opens D-eval attribute values.
    archived = read_csv(G1C / "evaluation_r4/item_evaluation.csv")
    preds = read_csv(pred_path)
    need(len(archived) == 80 and len(preds) == 80, "DEVAL_CARDINALITY_INVALID")
    eval_by_id = {r["opaque_image_id"]: r for r in archived}
    pred_by_id = {r["opaque_image_id"]: r for r in preds}
    need(len(eval_by_id) == 80 and len(pred_by_id) == 80 and set(eval_by_id) == set(pred_by_id), "DEVAL_ID_JOIN_INVALID")
    joined = []
    for image_id, a in eval_by_id.items():
        p = pred_by_id[image_id]
        need(a["state"] in STATES, "DEVAL_STATE_INVALID")
        if a["state"] in ("present", "absent_assessable"):
            need(STATES[a["state"]] is not None and int(a["y"]) == STATES[a["state"]], "DEVAL_STATE_Y_MISMATCH")
        else:
            need(a["y"] == "", "DEVAL_UNCERTAIN_Y_MUST_BE_EMPTY")
        for key in ("opaque_group_id", "candidate_kind", "study_role"):
            need(p[key] == a[key], "DEVAL_METADATA_MISMATCH:" + key)
        need(int(p["h12_prediction"]) == int(a["h12_prediction"]), "H12_ARCHIVE_MISMATCH")
        need(int(p["old_gc_prediction"]) == int(a["G_PLUSC_prediction"]), "OLD_GC_REPLAY_MISMATCH")
        if a["state"] in ("present", "absent_assessable"):
            joined.append({**p, "product": a["product"], "state": a["state"], "y": int(a["y"]),
                           "h12_prediction": int(p["h12_prediction"]),
                           "nearest_anchor_label": int(p["nearest_anchor_label"]),
                           "nearest_anchor_distance": float(p["nearest_anchor_distance"]),
                           "distance_margin": float(p["distance_margin"]),
                           "old_gc_prediction": int(p["old_gc_prediction"]),
                           "new_margin_prediction": int(p["new_margin_prediction"]),
                           "confidence_pass": int(p["confidence_pass"])})
    need(len(joined) == 78 and Counter(r["state"] for r in archived) ==
         Counter({"present": 23, "absent_assessable": 55, "unobservable_or_uncertain": 2}), "DEVAL_SUPPORT_CHANGED")
    need(sum(r["h12_prediction"] != r["y"] for r in joined) == 38
         and sum(r["h12_prediction"] == r["y"] for r in joined) == 40, "H12_WRONG_RIGHT_SUPPORT_CHANGED")

    systems = [("H12", "h12_prediction"), ("Archived G+C", "old_gc_prediction"),
               ("Distance margin", "new_margin_prediction")]
    main = []
    products = sorted({r["product"] for r in joined})
    for name, key in systems:
        m = confusion_metrics(joined, key)
        ch = change_counts(joined, key)
        product_bas = [confusion_metrics([r for r in joined if r["product"] == product], key)["ba"]
                       for product in products]
        defined = [x for x in product_bas if x is not None]
        main.append({"system": name, **m, **ch,
                     "macro_ba": sum(defined) / len(defined) if defined else None,
                     "defined_products": len(defined)})
    product_rows = []
    for product in products:
        pr = [r for r in joined if r["product"] == product]
        rec = {"product": product, "binary_n": len(pr), "present": sum(r["y"] == 1 for r in pr),
               "absent": sum(r["y"] == 0 for r in pr)}
        for name, key in systems:
            m, c = confusion_metrics(pr, key), change_counts(pr, key)
            rec.update({name + "_BA": m["ba"], name + "_FP": m["fp"], name + "_FN": m["fn"],
                        name + "_repairs": c["repairs"], name + "_repair_groups": c["repair_groups"],
                        name + "_harms": c["harms"], name + "_harm_groups": c["harm_groups"]})
        product_rows.append(rec)

    old_repairs = [r for r in joined if r["h12_prediction"] != r["y"] and r["old_gc_prediction"] == r["y"]]
    old_harms = [r for r in joined if r["h12_prediction"] == r["y"] and r["old_gc_prediction"] != r["y"]]
    need(len(old_repairs) == 2 and len(old_harms) == 0, "ARCHIVED_GC_2_REPAIRS_0_HARMS_REPRODUCTION_FAILED")
    new_repairs = [r for r in joined if r["h12_prediction"] != r["y"] and r["new_margin_prediction"] == r["y"]]
    new_harms = [r for r in joined if r["h12_prediction"] == r["y"] and r["new_margin_prediction"] != r["y"]]
    diff = {
        "new_repairs_not_in_old": [r for r in new_repairs if r["old_gc_prediction"] != r["y"]],
        "old_repairs_lost_by_new": [r for r in old_repairs if r["new_margin_prediction"] != r["y"]],
        "new_harms_not_in_old": [r for r in new_harms if r["old_gc_prediction"] == r["y"]],
        "old_harms_avoided_by_new": [r for r in old_harms if r["new_margin_prediction"] == r["y"]],
    }
    diff_summary = {k: {"views": len(v), "groups": len({r["opaque_group_id"] for r in v}),
                        "products": len({r["product"] for r in v})} for k, v in diff.items()}

    strata_rows = []
    for kind in ("REPRESENTATIVE_CANDIDATE", "STRESS_POOL_CANDIDATE"):
        subset = [r for r in joined if r["candidate_kind"] == kind]
        for name, key in systems:
            strata_rows.append({"stratum": kind, "system": name,
                                **confusion_metrics(subset, key), **change_counts(subset, key)})

    # Pairwise mechanism diagnostic: same product, same H12->anchor flip, different registered groups.
    mechanism_rows = []
    pair_totals = {"margin": [0.0, 0], "nearest_distance": [0.0, 0]}
    for product in products:
        for h, anchor in ((0, 1), (1, 0)):
            layer = [r for r in joined if r["product"] == product and r["confidence_pass"] == 1
                     and r["h12_prediction"] == h and r["nearest_anchor_label"] == anchor]
            fix = [r for r in layer if r["h12_prediction"] != r["y"]]
            harm = [r for r in layer if r["h12_prediction"] == r["y"]]
            margin_scores, distance_scores = [], []
            pairs = 0
            for good in fix:
                for bad in harm:
                    if good["opaque_group_id"] == bad["opaque_group_id"]:
                        continue
                    pairs += 1
                    dm = float(good["distance_margin"]) - float(bad["distance_margin"])
                    dd = float(good["nearest_anchor_distance"]) - float(bad["nearest_anchor_distance"])
                    margin_scores.append(1.0 if dm > 1e-12 else 0.5 if abs(dm) <= 1e-12 else 0.0)
                    distance_scores.append(1.0 if dd < -1e-12 else 0.5 if abs(dd) <= 1e-12 else 0.0)
            has_both = bool(pairs)
            mr = sum(margin_scores) / pairs if has_both else None
            dr = sum(distance_scores) / pairs if has_both else None
            if has_both:
                pair_totals["margin"][0] += sum(margin_scores); pair_totals["margin"][1] += pairs
                pair_totals["nearest_distance"][0] += sum(distance_scores); pair_totals["nearest_distance"][1] += pairs
            mechanism_rows.append({"product": product, "flip_direction": f"{h}->{anchor}",
                                   "views": len(layer), "groups": len({r["opaque_group_id"] for r in layer}),
                                   "repairable_views": len(fix), "harmful_views": len(harm), "comparable_cross_group_pairs": pairs,
                                   "larger_margin_prefers_repairable": mr,
                                   "smaller_nearest_distance_prefers_repairable": dr,
                                   "reference_0_5": 0.5 if has_both else None})
    mechanism_summary = {k: (v[0] / v[1] if v[1] else None) for k, v in pair_totals.items()}
    mechanism_summary["comparable_pairs"] = pair_totals["margin"][1]

    main_path = OUT / "evaluation_summary.csv"
    main_sha = write_csv(main_path, main)
    product_sha = write_csv(OUT / "product_summary.csv", product_rows)
    strata_sha = write_csv(OUT / "representative_stress_summary.csv", strata_rows)
    mechanism_sha = write_csv(OUT / "mechanism_pairing.csv", mechanism_rows)
    diff_rows = [{"comparison": k, **v} for k, v in diff_summary.items()]
    diff_sha = write_csv(OUT / "old_new_change_decomposition.csv", diff_rows)
    item_diff_rows = []
    for comparison, key in (("new_repair_not_old", "new_repairs_not_in_old"),
                            ("old_repair_lost", "old_repairs_lost_by_new"),
                            ("new_harm_not_old", "new_harms_not_in_old"),
                            ("old_harm_avoided", "old_harms_avoided_by_new")):
        for r in diff[key]:
            item_diff_rows.append({"comparison": comparison, "opaque_image_id": r["opaque_image_id"],
                                   "opaque_group_id": r["opaque_group_id"], "product": r["product"],
                                   "candidate_kind": r["candidate_kind"], "state": r["state"],
                                   "h12_prediction": r["h12_prediction"], "y": r["y"],
                                   "old_gc_prediction": r["old_gc_prediction"],
                                   "new_margin_prediction": r["new_margin_prediction"],
                                   "distance_margin": r["distance_margin"],
                                   "nearest_anchor_distance": r["nearest_anchor_distance"]})
    item_diff_sha = write_csv(OUT / "old_new_changed_cases.csv", item_diff_rows)
    result = {"schema": "lp.d6.p3.g1c.margin-replay.evaluation.v1", "status": "EXPLORATORY_REPLAY_COMPLETE",
              "target": "G1C FIRST human surface_abrasion_visible; official types excluded",
              "deval_unique_views": 80, "binary_views": len(joined), "uncertain_or_na": 2,
              "h12_wrong": 38, "h12_correct": 40, "four_state_support": dict(Counter(r["state"] for r in archived)),
              "systems": main, "product_macro_ba_defined_products": main[-1]["defined_products"],
              "old_vs_new_changes": diff_summary, "mechanism_pairwise_summary": mechanism_summary,
              "archive_gc_repairs": len(old_repairs), "archive_gc_harms": len(old_harms),
              "stage_b_prediction_sha256": sha(pred_path), "stage_b_seal_sha256": sha(seal_path),
              "prediction_sealed_before_deval_label_access": True,
              "deval_labels_source_sha256": sha(G1C / "evaluation_r4/item_evaluation.csv"),
              "official_types_read": False, "images_or_masks_opened": False, "training_or_feature_extraction": False,
              "output_sha256": {"evaluation_summary.csv": main_sha, "product_summary.csv": product_sha,
                                "representative_stress_summary.csv": strata_sha, "mechanism_pairing.csv": mechanism_sha,
                                "old_new_change_decomposition.csv": diff_sha, "old_new_changed_cases.csv": item_diff_sha}}
    write_json(OUT / "evaluation_summary.json", result)
    print(json.dumps({"status": result["status"], "support": {"n": len(joined), "uncertain_or_na": 2,
        "h12_wrong": 38, "h12_correct": 40}, "systems": main, "old_vs_new_changes": diff_summary,
        "mechanism_pairwise_summary": mechanism_summary}, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=("stage-a", "calibrate", "predict-deval", "evaluate"))
    parser.add_argument("--output-dir", default="outputs/research_d6/p3_g1c/distance_margin_replay_20261128_02",
                        help="new output directory under outputs/research_d6/p3_g1c; never the archived source run")
    parser.add_argument("--check-paths", action="store_true", help="check __file__ root and local prior-artifact paths without reading labels")
    args = parser.parse_args()
    global OUT
    OUT = resolve_output(args.output_dir)
    if args.check_paths:
        check_paths()
        return
    if args.stage is None:
        parser.error("stage is required unless --check-paths is used")
    prepare_output(args.stage)
    if args.stage == "stage-a": stage_a()
    elif args.stage == "calibrate": calibrate()
    elif args.stage == "predict-deval": predict_deval()
    else: evaluate()


if __name__ == "__main__":
    main()
