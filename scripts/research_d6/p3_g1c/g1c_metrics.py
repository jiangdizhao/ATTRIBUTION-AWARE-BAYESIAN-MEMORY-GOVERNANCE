"""Pure descriptive metric helpers shared by D-cal and evaluator processes."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any


def confusion(records: list[dict[str, Any]], truth_key: str, pred_key: str) -> dict[str, int]:
    tp = tn = fp = fn = 0
    for r in records:
        y, p = r.get(truth_key), r.get(pred_key)
        if y not in (0, 1) or p not in (0, 1):
            continue
        if y == 1 and p == 1: tp += 1
        elif y == 0 and p == 0: tn += 1
        elif y == 0 and p == 1: fp += 1
        else: fn += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "binary_n": tp + tn + fp + fn}


def rates_from_confusion(c: dict[str, int]) -> dict[str, float | None]:
    pos, neg = c["tp"] + c["fn"], c["tn"] + c["fp"]
    fnr = c["fn"] / pos if pos else None
    fpr = c["fp"] / neg if neg else None
    ba = (1.0 - fnr + 1.0 - fpr) / 2.0 if pos and neg else None
    return {"present_n": pos, "absent_n": neg, "fnr": fnr, "fpr": fpr, "ba": ba}


def group_equal_rate(records: list[dict[str, Any]], *, product_key: str, group_key: str,
                     denominator, numerator) -> tuple[float | None, dict[str, Any]]:
    products: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("y") not in (0, 1):
            continue
        products[str(r[product_key])][str(r[group_key])].append(r)
    product_rates = {}
    for product, groups in products.items():
        rates = []
        details = {}
        for group, rows in groups.items():
            den = sum(bool(denominator(r)) for r in rows)
            num = sum(bool(numerator(r)) for r in rows)
            rate = num / den if den else None
            details[group] = {"numerator": num, "denominator": den, "rate": rate}
            if rate is not None:
                rates.append(rate)
        product_rates[product] = {"rate": sum(rates) / len(rates) if rates else None,
                                  "defined_groups": len(rates), "groups": details}
    defined = [x["rate"] for x in product_rates.values() if x["rate"] is not None]
    return (sum(defined) / len(defined) if defined else None,
            {"product_rates": product_rates, "defined_products": len(defined)})


def average_precision(scores: list[float], labels: list[int]) -> float | None:
    if not labels or len(set(labels)) < 2:
        return None
    positives = sum(labels)
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    seen = found = 0
    total = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        tied_positive = sum(label for _, label in pairs[i:j])
        seen += j - i
        found += tied_positive
        if tied_positive:
            total += (tied_positive / positives) * (found / seen)
        i = j
    return total


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        rank_sum += avg_rank * sum(label for _, label in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def safe_finite(value: Any) -> bool:
    try:
        return isfinite(float(value))
    except (TypeError, ValueError):
        return False
