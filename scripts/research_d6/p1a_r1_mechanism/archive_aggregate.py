"""Build the Git-safe public aggregate archive from the ignored run outputs.

Only aggregate JSON/CSV sources are read. No item-level predictions, labels,
coordinates, feature arrays, model states, or event identities are opened.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "outputs/research_d6/p1a_r1_mechanism/run_20261216_03"
POINT = RUN / "point_diagnostic"
ARCHIVE = ROOT / "docs/research_preparation/p1a_r1_mechanism"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require_no_private_columns(rows: list[dict], forbidden: set[str], name: str) -> None:
    cols = set(rows[0]) if rows else set()
    found = cols & forbidden
    if found:
        raise RuntimeError(f"refusing to archive {name}; private columns: {sorted(found)}")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    mechanism = json.loads((RUN / "AGGREGATE_RESULTS.json").read_text(encoding="utf-8"))
    point = json.loads((POINT / "POINT_DIAGNOSTIC_AGGREGATE.json").read_text(encoding="utf-8"))
    learning = read_csv(RUN / "learning_curves.csv")
    product = read_csv(RUN / "product_metrics.csv")
    ranking = read_csv(RUN / "positive_negative_rank_summary.csv")
    events = read_csv(RUN / "event_effects.csv")
    rank_events = read_csv(RUN / "event_rank_changes.csv")
    parameters = read_csv(RUN / "parameter_changes.csv")
    decomposition = read_csv(RUN / "score_decomposition_aggregate.csv")
    point_product = point["product_summary"]
    stage_a_seal = json.loads((RUN / "stage_a/stage_a_seal.json").read_text(encoding="utf-8"))
    evaluator_receipt = json.loads((RUN / "evaluator_receipt.json").read_text(encoding="utf-8"))
    point_receipt = json.loads((POINT / "point_receipt_private.json").read_text(encoding="utf-8"))

    forbidden = {"image_id", "opaque_image_id", "sample_key", "opaque_group_id", "positive_id", "negative_id",
                 "point_x_normalized", "point_y_normalized", "y", "state", "score", "neighbor", "annotation"}
    for rows, name in ((learning, "learning curves"), (product, "product metrics"), (ranking, "ranking summary"),
                       (events, "event effects"), (rank_events, "event ranking changes"),
                       (parameters, "parameter changes"), (decomposition, "score decomposition")):
        require_no_private_columns(rows, forbidden, name)

    learning_fields = ["checkpoint", "arm", "binary_views", "future_views", "present", "absent", "uncertain",
                       "not_applicable", "tp", "tn", "fp", "fn", "fpr", "fnr", "ba", "ber",
                       "product_macro_ba", "product_macro_ber", "group_weighted_product_macro_ber",
                       "product_macro_ap", "product_macro_roc_auc", "repair_vs_a0", "harm_vs_a0",
                       "net_correct_vs_a0", "a2_reuse_views", "a2_neighbor_positive", "a2_neighbor_negative"]
    product_fields = ["checkpoint", "arm", "product", "n", "tp", "tn", "fp", "fn", "fpr", "fnr", "ba",
                      "ber", "ap", "roc_auc", "group_weighted_ber", "repair_vs_a0", "harm_vs_a0"]
    ranking_fields = ["checkpoint", "arm", "product", "pairs", "mean_pos_minus_neg", "median_pos_minus_neg",
                      "correct", "incorrect", "ties"]
    event_fields = ["event_index", "arm", "decision_flips", "FN_to_TP", "TN_to_FP", "FP_to_TN", "TP_to_FN", "unknown_flip"]
    event_rank_fields = ["event_index", "arm", "pairs", "direction_flips", "improved", "harmed"]
    parameter_fields = ["checkpoint", "arm", "delta_w_l2", "delta_b"]
    decomposition_fields = ["checkpoint", "arm", "subset", "n", "mean", "sd", "median", "min", "max", "delta_w_l2", "delta_b"]
    safe_tables = [
        ("LEARNING_CURVES.csv", learning, learning_fields),
        ("PRODUCT_METRICS.csv", product, product_fields),
        ("PAIRWISE_RANKING_SUMMARY.csv", ranking, ranking_fields),
        ("EVENT_EFFECTS.csv", events, event_fields),
        ("EVENT_RANKING_CHANGES.csv", rank_events, event_rank_fields),
        ("PARAMETER_CHANGES.csv", parameters, parameter_fields),
        ("SCORE_CHANGE_SUMMARY.csv", decomposition, decomposition_fields),
        ("POINT_PRODUCT_SUMMARY.csv", point_product, list(point_product[0].keys())),
    ]
    aggregate = {
        "schema": "lp.p1a.r1.mechanism.archive.v1",
        "archive_date": "2026-12-16",
        "reproducibility": {
            "source_commit": mechanism.get("source_commit"),
            "run_id": mechanism.get("run_id"),
            "python_version": sys.version.split()[0],
            "device": "CPU; CUDA disabled; two-thread limit",
            "analysis_lock_sha256": mechanism.get("analysis_lock_sha256"),
            "point_lock_sha256": point.get("point_lock_sha256"),
            "stage_a_seal_sha256": sha(RUN / "stage_a/stage_a_seal.json"),
            "stage_b_evaluator_receipt_sha256": sha(RUN / "evaluator_receipt.json"),
            "point_receipt_sha256": sha(POINT / "point_receipt_private.json"),
            "code_sha256": {
                name: sha(ROOT / "scripts/research_d6/p1a_r1_mechanism" / name)
                for name in ("common.py", "stage_a_predict.py", "stage_b_evaluate.py", "point_diagnostic.py",
                             "archive_aggregate.py", "test_synthetic.py", "test_point_synthetic.py")
            },
            "stage_a_source_code_sha256": stage_a_seal.get("source_code_sha256"),
            "stage_b_future_label_access_after_stage_a_seal": evaluator_receipt.get("future_label_access_after_seal"),
            "point_receipt_status": point_receipt.get("status"),
        },
        "mechanism_screen": mechanism,
        "point_diagnostic": point,
        "aggregate_tables": {name: {"rows": len(rows), "columns": fields} for name, rows, fields in safe_tables},
        "privacy": "No item-level identities, labels, coordinates, predictions, features, or model states are included.",
    }
    out = ARCHIVE / "AGGREGATE_RESULTS.json"
    out.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, rows, fields in safe_tables:
        write_csv(ARCHIVE / name, rows, fields)
    print(json.dumps({"aggregate": "AGGREGATE_RESULTS.json", "tables": {n: len(r) for n, r, _ in safe_tables}}, indent=2))


if __name__ == "__main__":
    main()
