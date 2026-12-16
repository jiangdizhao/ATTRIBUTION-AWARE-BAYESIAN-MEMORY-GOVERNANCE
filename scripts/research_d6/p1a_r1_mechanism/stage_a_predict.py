from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common import (LAMBDA, THRESHOLD, binary_state, read_csv, read_csv_columns, sha256_array,
                    sha256_file, stable_cosine_neighbor, write_csv, write_json)
from research_d6.p1b.core import RecursiveRidgeLearner


EXPECTED = {
    "outputs/research_d6/p1a_context/representation_index.csv":
        "30d1b9304596af275a64146eb089949dff5df0db2b885f10ff0442aea7988281",
    "outputs/research_d6/p1a_context/representations.npz":
        "76fa889f1aca88f05b375833a20e56637e0c15d2fef8c27ec1f52751dbcc49c0",
    "outputs/research_d6/p1a_context/run_configuration.json":
        "5f674ff23c265868f5752666efa847066bcca34626b014ee52ab884e778ef3ee",
    "outputs/research_d6/p1a_context/dfit_label_use_private.csv":
        "af872b7f611ce703b2d0aad7c5c1a348ce9b6fff9aeeb5654d3c5a6c684fcf5d",
    "outputs/research_d6/p1a_context/feedback_reveals_private.csv":
        "87132fdfeac41175ef89791c602b8416bcc99b6d0b4bae0f0cd1b521a9047682",
    "outputs/research_d6/p1a_context/query_event_seals.csv":
        "06d98141f0c462a314bc9019fe77571f4071131bb486939f2a57352104a8ca6f",
    "research_pilot/LP_W1_D5R_IMAGE_PILOT_V2_2V/p1_gate0_draft/D6_P1_WX_role_map_feedback_tape.csv":
        "13561809074aad72e2f13289723ccba8addc4768395480c50d3173abf66e8cc1",
}
CSV_FIELDS = [
    "protocol", "checkpoint", "role", "arm", "image_id", "product", "sample_key", "view",
    "score", "prediction", "output_kind", "neighbor_image_id", "neighbor_event_index",
    "neighbor_label", "cosine_similarity", "positive_anchors_before", "negative_anchors_before",
    "query_event_index", "query_event_id",
]
STATE_FIELDS = [
    "protocol", "event_index", "event_id", "image_id", "label_state", "binary_update",
    "a1_delta_intercept", "a1_intercept", "a3_state_sha256", "a3_update_seconds",
    "a2_anchor_count", "a2_positive_anchor_count", "a2_negative_anchor_count",
]


def sha(path: Path) -> str:
    return sha256_file(path)


def load_matrix(npz_path: Path, ids: list[str], index_rows: list[dict[str, str]]):
    with np.load(npz_path, allow_pickle=False) as archive:
        if "RC_Diff" not in archive.files:
            raise RuntimeError("RC_Diff missing from frozen representation archive")
        raw = np.asarray(archive["RC_Diff"], dtype=np.float64)
    if raw.shape != (102, 1024) or len(ids) != 102 or len(set(ids)) != 102:
        raise RuntimeError("frozen representation/index shape or identity mismatch")
    id_to_index = {iid: i for i, iid in enumerate(ids)}
    dfit_rows = [row for row in index_rows if row["data_role"] == "D-fit"]
    dfit_label_rows = read_csv(SOURCE / "outputs/research_d6/p1a_context/dfit_label_use_private.csv")
    labels = {}
    for row in dfit_label_rows:
        state = row["state_binary"].strip()
        labels[row["image_id"]] = int(state) if state in {"0", "1"} else None
    if len(dfit_rows) != 54 or len(dfit_label_rows) != 54:
        raise RuntimeError(f"D-fit identity mismatch: index={len(dfit_rows)}, labels={len(dfit_label_rows)}")
    dfit_ids = [row["image_id"] for row in dfit_rows if labels.get(row["image_id"]) in (0, 1)]
    if len(dfit_ids) != 52 or not set(dfit_ids).issubset(id_to_index):
        raise RuntimeError("D-fit binary support is not the registered 52")
    fit_indices = np.asarray([id_to_index[iid] for iid in dfit_ids], dtype=np.int64)
    y_fit = np.asarray([labels[iid] for iid in dfit_ids], dtype=np.int64)
    mean = raw[fit_indices].mean(axis=0)
    scale = raw[fit_indices].std(axis=0, ddof=0)
    zero_scale = scale < 1e-12
    scale[zero_scale] = 1.0
    standardized = (raw - mean) / scale

    manifest = read_csv(SOURCE / "outputs/research_d6/p1a_context/fit_standardization_manifest.csv")
    matched = [r for r in manifest if r["protocol"] == "X" and
               r["representation"] == "RC_Diff" and float(r["lambda"]) == 1.0]
    if len(matched) != 1:
        raise RuntimeError("expected exactly one X/RC-Diff/lambda=1 scaler receipt")
    receipt = matched[0]
    if int(receipt["fit_count"]) != len(y_fit):
        raise RuntimeError("D-fit fit count disagrees with standardization receipt")
    if sha256_array(mean) != receipt["mean_sha256"] or sha256_array(scale) != receipt["scale_sha256"]:
        raise RuntimeError("recomputed D-fit standardization does not match frozen A-I receipt")
    return standardized, id_to_index, dfit_ids, y_fit, mean, scale, int(zero_scale.sum()), labels


def read_x_event_state_after_seal(event_index: int, event_id: str, image_id: str) -> str:
    path = SOURCE / "outputs/research_d6/p1a_context/feedback_reveals_private.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        protocol_i, index_i, event_i, image_i, state_i = (
            header.index("protocol"), header.index("event_index"), header.index("event_id"),
            header.index("image_id"), header.index("label_state")
        )
        for row in reader:
            if row[protocol_i] == "X" and int(row[index_i]) == event_index:
                if row[event_i] != event_id or row[image_i] != image_id:
                    raise RuntimeError("current reveal identity mismatch")
                return row[state_i]
    raise RuntimeError(f"current authorized X reveal missing: event {event_index}")


def read_current_legacy_seal(event_index: int, include_state: bool = False) -> dict[str, str]:
    path = SOURCE / "outputs/research_d6/p1a_context/query_event_seals.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        names = ["protocol", "event_index", "event_id", "image_id", "pre_reveal_file", "pre_reveal_sha256"]
        if include_state:
            names += ["revealed_state", "update_count"]
        ix = {name: header.index(name) for name in names}
        for raw in reader:
            if raw[ix["protocol"]] == "X" and int(raw[ix["event_index"]]) == event_index:
                return {name: raw[ix[name]] for name in names}
    raise RuntimeError(f"legacy X event seal missing: {event_index}")


def score_old_event(path: Path) -> dict[str, float]:
    rows = read_csv(path)
    matched = [r for r in rows if r.get("representation") == "RC_Diff" and
               float(r.get("lambda", "nan")) == 1.0]
    if len(matched) != 1:
        raise RuntimeError(f"legacy query seal expected one RC_Diff row: {path}")
    return {"score": float(matched[0]["score_before_reveal"]),
            "prediction": int(matched[0]["prediction_before_reveal"])}


def score_old_checkpoint(path: Path) -> dict[str, dict[str, float]]:
    rows = read_csv(path)
    matched = [r for r in rows if r.get("representation") == "RC_Diff" and
               float(r.get("lambda", "nan")) == 1.0]
    result = {r["image_id"]: {"score": float(r["online_score"]),
                              "prediction": int(r["online_prediction"])} for r in matched}
    if len(result) != 24:
        raise RuntimeError(f"legacy future seal expected 24 X/RC_Diff rows: {path}")
    return result


def main() -> None:
    global SOURCE
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/research_d6/p1a_r1_mechanism/run_20261216_01"))
    args = parser.parse_args()
    SOURCE = args.source_root.resolve()
    OUT = args.output_dir.resolve()
    lock = OUT / "analysis_lock.md"
    if not lock.is_file():
        raise RuntimeError("analysis lock is missing; write and hash it before Stage A")
    existing_stage = OUT / "stage_a"
    if existing_stage.exists() and any(path.is_file() for path in existing_stage.rglob("*")):
        raise FileExistsError("Stage A already contains output; refusing overwrite")
    started = time.perf_counter()
    for rel, expected_hash in EXPECTED.items():
        actual = sha(SOURCE / rel)
        if actual != expected_hash:
            raise RuntimeError(f"locked input SHA mismatch: {rel}: {actual}")
    if sha(lock) != "5d1ccb0ff3db7976f0742e74d55ac1739d817abc9fea40059067c2c2f26862c7":
        raise RuntimeError("analysis lock SHA mismatch")

    input_dir = SOURCE / "outputs/research_d6/p1a_context"
    index_rows = read_csv(input_dir / "representation_index.csv")
    ids = [row["image_id"] for row in index_rows]
    with np.load(input_dir / "representations.npz", allow_pickle=False) as archive:
        if "RC_Diff" not in archive.files:
            raise RuntimeError("RC_Diff absent")
        raw_shape = archive["RC_Diff"].shape
    if raw_shape != (102, 1024):
        raise RuntimeError(f"RC-Diff cache shape mismatch: {raw_shape}")
    x_all, id_to_index, dfit_ids, y_fit, mean, scale, zero_dims, dfit_labels = load_matrix(
        input_dir / "representations.npz", ids, index_rows
    )

    tape_path = SOURCE / "research_pilot/LP_W1_D5R_IMAGE_PILOT_V2_2V/p1_gate0_draft/D6_P1_WX_role_map_feedback_tape.csv"
    tape = read_csv(tape_path)
    x_rows = [r for r in tape if r["protocol"] == "X" and
              r["feedback_or_future_role"] in {"feedback_query", "future_eval_candidate"}]
    events = sorted((r for r in x_rows if r["feedback_or_future_role"] == "feedback_query"),
                    key=lambda r: int(r["stream_order"]))
    future = [r for r in x_rows if r["feedback_or_future_role"] == "future_eval_candidate"]
    if len(events) != 12 or len(future) != 24 or len({r["image_id"] for r in future}) != 24:
        raise RuntimeError("locked X tape counts/identities mismatch")
    if len({r["event_id"] for r in events}) != 12 or len({r["image_id"] for r in events}) != 12:
        raise RuntimeError("X event identity duplication")
    if {r["product"] for r in events} & {r["product"] for r in future}:
        raise RuntimeError("X feedback/future products overlap")
    feedback_groups = {(r["product"], r["sample_key"]) for r in events}
    future_groups = {(r["product"], r["sample_key"]) for r in future}
    if feedback_groups & future_groups:
        raise RuntimeError("X feedback/future registered groups overlap")
    for row in [*events, *future]:
        item = next((r for r in index_rows if r["image_id"] == row["image_id"]), None)
        if item is None or item["data_role"] != "D-dev":
            raise RuntimeError("X tape identity outside registered D-dev features")
        for key in ("product", "sample_key", "view"):
            if item[key] != row[key]:
                raise RuntimeError(f"X tape / representation-index {key} mismatch")
    event_seal_meta = read_csv_columns(input_dir / "query_event_seals.csv",
                                       {"protocol", "event_index", "event_id", "image_id"})
    selected_meta = sorted([r for r in event_seal_meta if r["protocol"] == "X"],
                           key=lambda r: int(r["event_index"]))
    if len(selected_meta) != 12:
        raise RuntimeError("X legacy query event seal count mismatch")
    for position, (event, old) in enumerate(zip(events, selected_meta), start=1):
        if int(old["event_index"]) != position or old["event_id"] != event["event_id"] or old["image_id"] != event["image_id"]:
            raise RuntimeError("X tape / historical event identity or order mismatch")

    x_fit = x_all[[id_to_index[iid] for iid in dfit_ids]]
    learner = RecursiveRidgeLearner(LAMBDA)
    learner.initialize(x_fit, y_fit)
    initial_w = learner.w.copy()
    initial_score = lambda xv: np.asarray(xv, dtype=np.float64) @ initial_w[:-1] + initial_w[-1]
    initial_state_sha = learner.state_digest()
    n_fit = len(y_fit)
    if n_fit != 52:
        raise RuntimeError(f"expected n_fit=52, got {n_fit}")

    meta_by_id = {r["image_id"]: r for r in index_rows}
    future_x = {r["image_id"]: x_all[id_to_index[r["image_id"]]] for r in future}
    event_x = {r["image_id"]: x_all[id_to_index[r["image_id"]]] for r in events}

    # Legacy cp0–cp12 scores and query seals are read only after the lock is frozen.
    def make_predictions(checkpoint: int, query: dict[str, str] | None = None):
        rows = []
        histories = sum(1 for a in anchors if int(a["y"]) == 1), sum(1 for a in anchors if int(a["y"]) == 0)
        targets = []
        if query is not None:
            targets.append(("feedback_query_pre_reveal", query, event_x[query["image_id"]]))
        targets.extend(("future_eval_candidate", item, future_x[item["image_id"]]) for item in future)
        for role, item, x in targets:
            group = (item["product"], item["sample_key"])
            f0 = float(initial_score(x.reshape(1, -1))[0])
            a3_score = float(learner.predict_scores(x.reshape(1, -1))[0])
            a1_score = f0 + float(a1_delta)
            neighbor, similarity = stable_cosine_neighbor(x, anchors, group)
            if neighbor is None:
                a2_prediction = int(f0 >= THRESHOLD)
                a2_score = f0
                out_kind = "f0_fallback_no_legal_neighbor"
                anchor_id = anchor_event = anchor_label = None
            else:
                a2_prediction = int(neighbor["y"])
                a2_score = None
                out_kind = "one_nn_reuse"
                anchor_id = str(neighbor["image_id"])
                anchor_event = int(neighbor["event_index"])
                anchor_label = int(neighbor["y"])
            for arm, score, pred, kind, n_id, n_event, n_label, sim in (
                ("A0", f0, int(f0 >= THRESHOLD), "frozen_f0", None, None, None, None),
                ("A1", a1_score, int(a1_score >= THRESHOLD), "intercept_only", None, None, None, None),
                ("A2", a2_score, a2_prediction, out_kind, anchor_id, anchor_event, anchor_label, similarity),
                ("A3", a3_score, int(a3_score >= THRESHOLD), "recursive_ridge", None, None, None, None),
            ):
                rows.append({
                    "protocol": "X", "checkpoint": checkpoint, "role": role, "arm": arm,
                    "image_id": item["image_id"], "product": item["product"],
                    "sample_key": item["sample_key"], "view": item["view"], "score": score,
                    "prediction": pred, "output_kind": kind, "neighbor_image_id": n_id,
                    "neighbor_event_index": n_event, "neighbor_label": n_label,
                    "cosine_similarity": sim, "positive_anchors_before": histories[0],
                    "negative_anchors_before": histories[1],
                    "query_event_index": query["event_index"] if query else None,
                    "query_event_id": query["event_id"] if query else None,
                })
        return rows

    pre_dir = OUT / "stage_a" / "pre_reveal"
    cp_dir = OUT / "stage_a" / "future_checkpoints"
    reveal_dir = OUT / "stage_a" / "reveals"
    for d in (pre_dir, cp_dir, reveal_dir):
        d.mkdir(parents=True, exist_ok=True)
    if any(any(d.iterdir()) for d in (pre_dir, cp_dir, reveal_dir)):
        raise FileExistsError("write-once Stage A directory is not empty")

    anchors: list[dict[str, object]] = []
    valid_reveals: list[tuple[float, int]] = []
    a1_delta = 0.0
    state_rows = []
    a3_weights = [learner.w.copy()]
    a1_intercepts = [float(initial_w[-1])]
    cp0_rows = make_predictions(0)
    cp0_sha = write_csv(cp_dir / "X_cp00.csv", cp0_rows, CSV_FIELDS)
    # Read historical score-only seals, never future annotations.
    old_cp0 = score_old_checkpoint(input_dir / "sealed_future_checkpoints" / "X_cp00.csv")
    current_cp0 = {r["image_id"]: r for r in cp0_rows if r["arm"] == "A3"}
    cp0_diff = max(abs(float(current_cp0[iid]["score"]) - old_cp0[iid]["score"]) for iid in old_cp0)
    cp0_predictions_equal = all(int(current_cp0[iid]["prediction"]) == old_cp0[iid]["prediction"] for iid in old_cp0)
    if cp0_diff > 1e-8 or not cp0_predictions_equal:
        raise RuntimeError("historical A-I future score mismatch at checkpoint 0")
    # First-event pre-reveal seal contains the query plus all future predictions under f0.
    prior_max_score_diff = cp0_diff
    query_checks = []
    historical_checkpoint_diffs = [{"checkpoint": 0, "max_score_abs_diff": cp0_diff,
                                    "predictions_equal": cp0_predictions_equal,
                                    "legacy_sha256": sha(input_dir / "sealed_future_checkpoints" / "X_cp00.csv"),
                                    "new_sha256": cp0_sha}]

    for event_index, event in enumerate(events, start=1):
        query_meta = dict(event, event_index=event_index)
        current_rows = make_predictions(event_index - 1, query=query_meta)
        pre_path = pre_dir / f"X_event{event_index:02d}_pre_reveal.csv"
        pre_sha = write_csv(pre_path, current_rows, CSV_FIELDS)
        legacy_event = read_current_legacy_seal(event_index)
        if legacy_event["event_id"] != event["event_id"] or legacy_event["image_id"] != event["image_id"]:
            raise RuntimeError("legacy sealed query identity mismatch")
        old_pre_path = input_dir / legacy_event["pre_reveal_file"]
        if sha(old_pre_path) != legacy_event["pre_reveal_sha256"]:
            raise RuntimeError("legacy sealed query file hash mismatch")
        old_score = score_old_event(old_pre_path)
        a3_query = next(r for r in current_rows if r["role"] == "feedback_query_pre_reveal" and r["arm"] == "A3")
        qdiff = abs(float(a3_query["score"]) - old_score["score"])
        prior_max_score_diff = max(prior_max_score_diff, qdiff)
        if qdiff > 1e-8 or int(a3_query["prediction"]) != old_score["prediction"]:
            raise RuntimeError(f"historical A-I query score mismatch at event {event_index}")
        query_checks.append({"event_index": event_index, "score_abs_diff": qdiff,
                             "prediction_equal": True, "legacy_seal_sha256": legacy_event["pre_reveal_sha256"],
                             "new_pre_reveal_sha256": pre_sha})

        # Only now reveal this event's previously queried binary attribute state.
        state = read_x_event_state_after_seal(event_index, event["event_id"], event["image_id"])
        if state not in {"present", "absent_assessable", "unobservable_or_uncertain", "not_applicable"}:
            raise RuntimeError(f"illegal X feedback state: {state}")
        current_legacy_seal = read_current_legacy_seal(event_index, include_state=True)
        if current_legacy_seal["revealed_state"] != state:
            raise RuntimeError("current feedback reveal disagrees with the archived event seal")
        y = binary_state(state)
        update_seconds = 0.0
        if y is not None:
            valid_reveals.append((float(a3_query["score"]), int(y)))
            a1_delta = sum(label - score for score, label in valid_reveals) / (n_fit + LAMBDA + len(valid_reveals))
            update_seconds = learner.observe(event_x[event["image_id"]], int(y), event["event_id"])
            anchors.append({
                "event_index": event_index, "event_id": event["event_id"],
                "image_id": event["image_id"], "product": event["product"],
                "sample_key": event["sample_key"], "y": int(y),
                "x": event_x[event["image_id"]].copy(),
            })
        a1_intercepts.append(float(initial_w[-1] + a1_delta))
        a3_weights.append(learner.w.copy())
        reveal_record = {
            "protocol": "X", "event_index": event_index, "event_id": event["event_id"],
            "image_id": event["image_id"], "label_state": state, "binary_y": y,
            "binary_update": y is not None,
            "pre_reveal_prediction_sha256": pre_sha,
            "a1_delta_intercept": a1_delta, "a1_intercept": float(initial_w[-1] + a1_delta),
            "a3_state_sha256": learner.state_digest(), "a3_update_seconds": update_seconds,
            "a2_anchor_count": len(anchors), "a2_positive_anchor_count": sum(int(a["y"]) == 1 for a in anchors),
            "a2_negative_anchor_count": sum(int(a["y"]) == 0 for a in anchors),
        }
        reveal_hash = write_json(reveal_dir / f"X_event{event_index:02d}_reveal.json", reveal_record)
        state_rows.append({k: reveal_record[k] for k in STATE_FIELDS})

        cp_rows = make_predictions(event_index)
        cp_path = cp_dir / f"X_cp{event_index:02d}.csv"
        cp_sha = write_csv(cp_path, cp_rows, CSV_FIELDS)
        old_path = input_dir / "sealed_future_checkpoints" / f"X_cp{event_index:02d}.csv"
        old = score_old_checkpoint(old_path)
        current_a3 = {r["image_id"]: r for r in cp_rows if r["arm"] == "A3"}
        if set(current_a3) != set(old):
            raise RuntimeError(f"historical future ID mismatch at checkpoint {event_index}")
        diffs = [abs(float(current_a3[iid]["score"]) - old[iid]["score"]) for iid in old]
        max_diff = max(diffs, default=0.0)
        historical_checkpoint_diffs.append({"checkpoint": event_index, "max_score_abs_diff": max_diff,
                                            "predictions_equal": all(int(current_a3[iid]["prediction"]) == old[iid]["prediction"] for iid in old),
                                            "legacy_sha256": sha(old_path), "new_sha256": cp_sha})
        prior_max_score_diff = max(prior_max_score_diff, max_diff)
        if max_diff > 1e-8 or not historical_checkpoint_diffs[-1]["predictions_equal"]:
            raise RuntimeError(f"historical A-I future score mismatch at checkpoint {event_index}")

    states_path = OUT / "stage_a" / "a1_a3_state_history_private.npz"
    if states_path.exists():
        raise FileExistsError(states_path)
    np.savez_compressed(
        states_path,
        a3_w_by_checkpoint=np.asarray(a3_weights, dtype=np.float64),
        a1_intercept_by_checkpoint=np.asarray(a1_intercepts, dtype=np.float64),
        dfit_mean=mean.astype(np.float64),
        dfit_scale=scale.astype(np.float64),
        a3_initial_state_sha256=np.asarray([initial_state_sha]),
    )
    write_csv(OUT / "stage_a" / "feedback_state_private.csv", state_rows, STATE_FIELDS)
    files = sorted(p for p in (OUT / "stage_a").rglob("*") if p.is_file())
    seal = {
        "schema": "lp.p1a.r1.stage_a.v1",
        "status": "SEALED",
        "protocol": "X",
        "arms": ["A0", "A1", "A2", "A3"],
        "checkpoints": list(range(13)),
        "dfit_rows": 54, "dfit_binary_rows": int(len(y_fit)),
        "feedback_events": 12, "binary_feedback_reveals": len(valid_reveals),
        "future_views": 24, "future_labels_read": False,
        "images_or_masks_opened": False, "gpu_used": False, "new_features_extracted": False,
        "analysis_lock_sha256": sha(lock),
        "source_files_sha256": EXPECTED,
        "source_code_sha256": {
            "stage_a_predict.py": sha(Path(__file__)),
            "common.py": sha(HERE / "common.py"),
            "p1b_core.py": sha(HERE.parents[1] / "research_d6" / "p1b" / "core.py"),
        },
        "standardization": {"fit_count": n_fit, "zero_scale_dims_replaced": zero_dims,
                            "mean_sha256": sha256_array(mean), "scale_sha256": sha256_array(scale)},
        "initial_state_sha256": initial_state_sha,
        "historical_a_i_max_score_abs_diff": prior_max_score_diff,
        "historical_query_checks": query_checks,
        "historical_future_checkpoint_checks": historical_checkpoint_diffs,
        "output_files": {str(p.relative_to(OUT)): sha(p) for p in files},
        "runtime_seconds": time.perf_counter() - started,
        "device": "CPU",
        "threads": 2,
    }
    seal_path = OUT / "stage_a" / "stage_a_seal.json"
    write_json(seal_path, seal)
    print(json.dumps({
        "status": seal["status"], "feedback_events": 12, "binary_feedback_reveals": len(valid_reveals),
        "future_views": 24, "checkpoints": 13, "historical_a_i_max_score_abs_diff": prior_max_score_diff,
        "stage_a_seal_sha256": sha(seal_path), "runtime_seconds": seal["runtime_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
