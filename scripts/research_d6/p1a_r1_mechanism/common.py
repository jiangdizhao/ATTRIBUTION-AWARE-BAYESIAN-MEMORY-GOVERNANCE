from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

STATE_TO_Y = {
    "present": 1,
    "absent_assessable": 0,
    "unobservable_or_uncertain": None,
    "not_applicable": None,
}
THRESHOLD = 0.5
LAMBDA = 1.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(value.dtype.str.encode("ascii"))
    h.update(repr(value.shape).encode("ascii"))
    h.update(value.tobytes())
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_csv_columns(path: Path, keep: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indices = {name: header.index(name) for name in keep}
        return [{name: raw[index] for name, index in indices.items()} for raw in reader]


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"write-once refusal: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})
    return sha256_file(path)


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"write-once refusal: {path}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(path)


def binary_state(value: str) -> int | None:
    if value not in STATE_TO_Y:
        raise ValueError(f"invalid attribute state: {value!r}")
    return STATE_TO_Y[value]


def stable_cosine_neighbor(
    query: np.ndarray,
    anchors: Sequence[Mapping[str, object]],
    query_group: tuple[str, str],
) -> tuple[Mapping[str, object] | None, float | None]:
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        return None, None
    eligible = [
        anchor for anchor in anchors
        if (str(anchor["product"]), str(anchor["sample_key"])) != query_group
    ]
    if not eligible:
        return None, None
    # Keep event order; np.argmax resolves exact ties to the earliest revealed item.
    eligible = sorted(eligible, key=lambda item: (int(item["event_index"]), str(item["image_id"])))
    sims = []
    for anchor in eligible:
        x = np.asarray(anchor["x"], dtype=np.float64).reshape(-1)
        xn = float(np.linalg.norm(x))
        sims.append(float(np.dot(q, x) / (qn * xn)) if xn > 1e-12 else -np.inf)
    best_index = int(np.argmax(np.asarray(sims, dtype=np.float64)))
    if not np.isfinite(sims[best_index]):
        return None, None
    return eligible[best_index], float(sims[best_index])


def intercept_delta(
    f0_feedback_scores: Sequence[float],
    revealed_y: Sequence[int],
    n_fit: int,
    regularization: float,
) -> float:
    if len(f0_feedback_scores) != len(revealed_y):
        raise ValueError("intercept residual/label length mismatch")
    q = len(revealed_y)
    if q == 0:
        return 0.0
    residual = sum(float(y) - float(score) for score, y in zip(f0_feedback_scores, revealed_y))
    return residual / (int(n_fit) + float(regularization) + q)


def group_weighted_product_ber(
    rows: Sequence[Mapping[str, object]],
    prediction_key: str,
) -> tuple[float | None, dict[str, dict[str, object]]]:
    by_product: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        if row.get("y") in (None, ""):
            continue
        by_product.setdefault(str(row["product"]), []).append(row)
    product_stats: dict[str, dict[str, object]] = {}
    defined = []
    for product, items in sorted(by_product.items()):
        class_rates = []
        class_support: dict[int, int] = {}
        group_support: dict[int, int] = {}
        for klass in (0, 1):
            group_errors = []
            for group in sorted({str(item["sample_key"]) for item in items}):
                group_items = [
                    item for item in items
                    if str(item["sample_key"]) == group and int(item["y"]) == klass
                ]
                if not group_items:
                    continue
                errors = [int(int(item[prediction_key]) != klass) for item in group_items]
                group_errors.append(float(np.mean(errors)))
            class_support[klass] = sum(int(int(item["y"]) == klass) for item in items)
            group_support[klass] = len(group_errors)
            class_rates.append(float(np.mean(group_errors)) if group_errors else float("nan"))
        if np.isfinite(class_rates).all():
            ber = float((class_rates[0] + class_rates[1]) / 2.0)
            defined.append(ber)
        else:
            ber = None
        product_stats[product] = {
            "ber_group_weighted": ber,
            "ba_group_weighted": None if ber is None else 1.0 - ber,
            "n_binary_views": len(items),
            "n_groups": len({str(item["sample_key"]) for item in items}),
            "present_views": class_support[1],
            "absent_views": class_support[0],
            "present_groups_with_support": group_support[1],
            "absent_groups_with_support": group_support[0],
        }
    return (float(np.mean(defined)) if defined else None), product_stats


def minimum_uniform_threshold_disagreement(
    scores: Sequence[float],
    target_predictions: Sequence[int],
) -> dict[str, object]:
    values = np.asarray(scores, dtype=np.float64)
    target = np.asarray(target_predictions, dtype=np.int8)
    if values.ndim != 1 or target.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("invalid threshold comparison vectors")
    candidates = {-np.inf, np.inf}
    for value in np.unique(values):
        candidates.add(float(value))
        candidates.add(float(np.nextafter(value, np.inf)))
    best = None
    for threshold in sorted(candidates):
        predicted = (values >= threshold).astype(np.int8)
        mismatches = int(np.sum(predicted != target))
        # Deterministic tie break: choose the greatest threshold among equally good rules.
        secondary = -threshold if np.isfinite(threshold) else (-np.inf if threshold == np.inf else np.inf)
        candidate = (mismatches, secondary)
        if best is None or candidate < best[0]:
            best = (candidate, float(threshold), predicted)
    assert best is not None
    return {
        "minimum_disagreement": best[0][0],
        "threshold": best[1],
        "threshold_predictions": best[2].astype(int).tolist(),
        "a3_positive_threshold_negative": int(np.sum((target == 1) & (best[2] == 0))),
        "a3_negative_threshold_positive": int(np.sum((target == 0) & (best[2] == 1))),
    }
