"""Label-free G1C Stage A.

This module reads only registered G1A identities/scores, the existing H12
history receipt and the already-authorized old X feedback event ledger. It has
no annotation/evaluator-label path or import.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, read_csv, read_json, require, sha_file, write_csv, write_json

G1A = ROOT / "outputs/research_d6/p3_g1a/run_20261121_01"
REPLAY = ROOT / "outputs/research_d6/p2/correction_memory_replay/run_20261119_01"
EXPECTED_ROLES_SHA = "7e402d017ac6795f0a5c4ed6bf7493244e872e6e288fd88a3f11ecdf031be443"
EXPECTED_SCORES_SHA = "a77163d20cb2c96c44c59cb951367cebefec2625ad6c62bf536e099e6e404340"
EXPECTED_H12_STATE = "8c81a8c61c9dae934ce071827d27b51e42a7dd25def233454341fe81c2cbaa76"
EXPECTED_H12_THETA = "bb8232f44907a9f063e11d3dd8ff3ed1ea4c207876326396b057591abab03dc4"
EXPECTED_FEATURE_MANIFEST = "3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf"
EXPECTED_INPUT_MANIFEST = "820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63"


def run() -> dict:
    out = RUN / "stage_a_predictions.csv"
    seal_path = RUN / "stage_a_seal.json"
    require(not out.exists() and not seal_path.exists(), "STAGE_A_REFUSES_OVERWRITE")
    role_path = G1A / "development_roles.csv"
    score_path = G1A / "unlabeled_scores.csv"
    history_path = G1A / "history/history_validation.json"
    theta_path = G1A / "history/h12_theta.npy"
    anchor_feature_path = G1A / "history/anchor_features.npz"
    feature_manifest_path = ROOT / "outputs/research_d6/p2/e2a1/dinov2/feature_manifest.csv"
    input_manifest_path = ROOT / "outputs/research_d6/p2/e2a1/registered_input_manifest.csv"
    replay_path = REPLAY / "event_anchors.csv"
    for p in (role_path, score_path, history_path, theta_path, anchor_feature_path,
              feature_manifest_path, input_manifest_path, replay_path):
        require(p.is_file(), f"STAGE_A_INPUT_MISSING:{p.name}")

    require(sha_file(role_path) == EXPECTED_ROLES_SHA, "STAGE_A_ROLE_SHA_MISMATCH")
    require(sha_file(score_path) == EXPECTED_SCORES_SHA, "STAGE_A_SCORE_SHA_MISMATCH")
    theta = np.ascontiguousarray(np.load(theta_path, allow_pickle=False), dtype=np.float64)
    require(hashlib.sha256(theta.tobytes()).hexdigest() == EXPECTED_H12_THETA,
            "STAGE_A_H12_THETA_ARRAY_SHA_MISMATCH")
    require(sha_file(feature_manifest_path) == EXPECTED_FEATURE_MANIFEST, "STAGE_A_FEATURE_MANIFEST_SHA_MISMATCH")
    require(sha_file(input_manifest_path) == EXPECTED_INPUT_MANIFEST, "STAGE_A_INPUT_MANIFEST_SHA_MISMATCH")
    history = read_json(history_path)
    require(history.get("status") == "PASS" and history.get("checkpoint") == 12
            and history.get("h12_state_npz_sha256") == EXPECTED_H12_STATE
            and history.get("h12_theta_sha256") == EXPECTED_H12_THETA
            and history.get("feature_manifest_sha256") == EXPECTED_FEATURE_MANIFEST
            and history.get("new_attribute_labels_read") is False
            and history.get("protected_storage_accessed") is False,
            "STAGE_A_HISTORY_RECEIPT_INVALID")

    roles = read_csv(role_path)
    scores = read_csv(score_path)
    require(len(roles) == 120 and len({r["opaque_image_id"] for r in roles}) == 120,
            "STAGE_A_SELECTED_ID_CARDINALITY")
    require(len(scores) == 216 and len({r["opaque_image_id"] for r in scores}) == 216,
            "STAGE_A_UNLABELED_SCORE_CARDINALITY")
    score_by_id = {r["opaque_image_id"]: r for r in scores}
    anchors_rows = [r for r in read_csv(replay_path) if r["protocol"] == "X"]
    require(len(anchors_rows) == 12 and {int(r["event_index"]) for r in anchors_rows} == set(range(1, 13)),
            "STAGE_A_OLD_X_EVENT_COUNT_OR_ORDER")
    anchors_rows.sort(key=lambda r: int(r["event_index"]))
    old_query_abs = [abs(float(r["query_score_before_reveal"])) for r in anchors_rows]
    require(all(np.isfinite(old_query_abs)), "STAGE_A_OLD_QUERY_SCORE_NONFINITE")
    confidence_cutoff = float(statistics.median(old_query_abs))
    anchor_rows = [r for r in anchors_rows if r["write_anchor"] == "1"]
    require(len(anchor_rows) == 5 and len({r["image_id"] for r in anchor_rows}) == 5,
            "STAGE_A_OLD_ANCHOR_COUNT")
    require({r["label"] for r in anchor_rows} == {"0", "1"}
            and sum(r["label"] == "1" for r in anchor_rows) == 2,
            "STAGE_A_OLD_ANCHOR_LABEL_COUNTS")
    anchor_map = {r["image_id"]: r for r in anchor_rows}

    with np.load(anchor_feature_path, allow_pickle=False) as history_features:
        hist_ids = [str(x) for x in history_features["image_ids"].tolist()]
        hist_events = [int(x) for x in history_features["event_indices"].tolist()]
    expected_history = sorted((r["image_id"], int(r["event_index"])) for r in anchor_rows)
    require(sorted(zip(hist_ids, hist_events)) == expected_history, "STAGE_A_HISTORY_ANCHOR_IDENTITY_MISMATCH")
    history_anchor_checks = {r["opaque_image_id"] for r in history.get("anchor_pre_reveal_checks", [])}
    require(history_anchor_checks == set(anchor_map), "STAGE_A_HISTORY_RECEIPT_ANCHOR_ID_MISMATCH")

    output_rows = []
    for role in roles:
        image_id = role["opaque_image_id"]
        score = score_by_id.get(image_id)
        require(score is not None, "STAGE_A_SELECTED_ID_MISSING_SCORE")
        h_logit = float(score["h_logit"])
        h = int(h_logit >= 0.0)
        require(np.isfinite(h_logit) and int(score["h_prediction"]) == h, "STAGE_A_H12_SCORE_INVALID")
        require(score["study_role"] == role["study_role"] and score["opaque_group_id"] == role["opaque_group_id"]
                and score["product_slot"] == role["product_slot"] and score["view"] == role["view"],
                "STAGE_A_SCORE_ROLE_IDENTITY_MISMATCH")
        gid = score["global_anchor_id"]
        lid = score["mixed_anchor_id"]
        require(gid in anchor_map and lid in anchor_map, "STAGE_A_NEAREST_ANCHOR_NOT_REGISTERED")
        require(image_id not in anchor_map, "STAGE_A_SELF_MATCH_FORBIDDEN")
        gd, ld = float(score["global_distance"]), float(score["mixed_distance"])
        require(np.isfinite(gd) and 0.0 <= gd <= 1.0 and np.isfinite(ld) and 0.0 <= ld <= 1.0,
                "STAGE_A_DISTANCE_OUT_OF_RANGE")
        require(int(score["global_anchor_event"]) == int(anchor_map[gid]["event_index"])
                and int(score["mixed_anchor_event"]) == int(anchor_map[lid]["event_index"]),
                "STAGE_A_ANCHOR_EVENT_MISMATCH")
        confidence_pass = abs(h_logit) <= confidence_cutoff
        row = {
            "opaque_image_id": image_id,
            "opaque_group_id": role["opaque_group_id"],
            "product_slot": role["product_slot"],
            "study_role": role["study_role"],
            "candidate_kind": role["candidate_kind"],
            "view": role["view"],
            "checkpoint": 12,
            "h12_logit": h_logit,
            "h12_prediction": h,
            "g_anchor_id": gid,
            "g_anchor_event": int(anchor_map[gid]["event_index"]),
            "g_anchor_label": int(anchor_map[gid]["label"]),
            "g_distance": gd,
            "g_confidence_gate_pass": int(confidence_pass),
            "l_anchor_id": lid,
            "l_anchor_event": int(anchor_map[lid]["event_index"]),
            "l_anchor_label": int(anchor_map[lid]["label"]),
            "l_distance": ld,
            "l_confidence_gate_pass": int(confidence_pass),
            "never_reuse_prediction": h,
        }
        output_rows.append(row)

    fields = list(output_rows[0].keys())
    write_csv(out, output_rows, fields)
    seal = {
        "schema": "lp.d6.p3.g1c.stage-a-seal.v1",
        "status": "SEALED_LABEL_FREE_PREDICTIONS",
        "prediction_count": len(output_rows),
        "selected_unique_ids": len({r["opaque_image_id"] for r in output_rows}),
        "roles_sha256": sha_file(role_path),
        "unlabeled_scores_sha256": sha_file(score_path),
        "history_validation_sha256": sha_file(history_path),
        "h12_theta_file_sha256": sha_file(theta_path),
        "h12_theta_array_sha256": hashlib.sha256(theta.tobytes()).hexdigest(),
        "anchor_feature_archive_sha256": sha_file(anchor_feature_path),
        "old_x_event_ledger_sha256": sha_file(replay_path),
        "h12_state_sha256": EXPECTED_H12_STATE,
        "feature_manifest_sha256": EXPECTED_FEATURE_MANIFEST,
        "registered_input_manifest_sha256": EXPECTED_INPUT_MANIFEST,
        "historical_anchor_count": len(anchor_map),
        "historical_anchor_positive": sum(int(r["label"]) == 1 for r in anchor_rows),
        "historical_anchor_negative": sum(int(r["label"]) == 0 for r in anchor_rows),
        "old_x_query_event_count_for_confidence_gate": len(anchors_rows),
        "confidence_gate_abs_h_logit_median": confidence_cutoff,
        "stage_a_prediction_file": out.name,
        "stage_a_prediction_sha256": sha_file(out),
        "stage_a_code_sha256": sha_file(Path(__file__)),
        "label_files_read": False,
        "dcal_or_deval_label_values_used": False,
        "never_reuse_equals_h12": all(r["never_reuse_prediction"] == r["h12_prediction"] for r in output_rows),
    }
    write_json(seal_path, seal)
    return seal


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: v for k, v in result.items() if "sha256" in k or k in {
        "status", "prediction_count", "selected_unique_ids", "historical_anchor_count",
        "historical_anchor_positive", "historical_anchor_negative", "confidence_gate_abs_h_logit_median",
        "never_reuse_equals_h12", "label_files_read"}}, indent=2))
