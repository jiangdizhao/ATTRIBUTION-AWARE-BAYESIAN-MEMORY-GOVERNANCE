"""Outcome-blind category freeze from explicit permission/identity manifests."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .core import canonical_sha256


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
REQUIRED_DIGESTS = (
    "p0_receipt_sha256", "binary_tape_sha256", "dataset_release_sha256",
    "identity_manifest_sha256", "support_manifest_sha256", "c64_manifest_sha256",
    "role_manifest_sha256", "stream_manifest_sha256", "checkpoint_sha256",
)
OUTCOME_OR_MASK_SELECTION_KEYS = {
    "auroc", "ap", "ber", "fpr", "fnr", "defect_count", "defect_ratio",
    "mask_count", "valid_mask_count", "query_count", "repair_count", "harm_count",
}


def freeze_first_two_eligible(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Freeze the first two products lexicographically using identity/permission only.

    No result, label prevalence, Mask prevalence, or performance field may enter
    the selection.  The caller must provide exactly the approved P0 metadata
    intersection; an empty or incomplete intersection returns a blocking
    record, never a guessed category.
    """
    eligible = []
    seen: set[str] = set()
    for raw in rows:
        row = dict(raw)
        forbidden = OUTCOME_OR_MASK_SELECTION_KEYS.intersection(k.lower() for k in row)
        if forbidden:
            raise ValueError(f"category freeze received outcome/Mask selection fields: {sorted(forbidden)}")
        category = str(row.get("category", "")).strip()
        if not category or category in seen:
            raise ValueError("category metadata has a missing or duplicate product name")
        seen.add(category)
        if row.get("condition_id") != "P0" or row.get("support_seed") != 0 or row.get("stream_seed") != 0:
            continue
        permission_flags = (
            "source_side_approved", "historical_p0_recoverable",
            "binary_tape_reusable_authorized", "rich_evidence_attempt_authorized",
        )
        if any(row.get(flag) is not True for flag in permission_flags):
            continue
        if row.get("protected_overlap_status") != "CLEAR":
            continue
        if row.get("support_count") != 4 or row.get("c64_count") != 64:
            continue
        if not GIT_SHA_RE.fullmatch(str(row.get("p0_source_commit", ""))):
            continue
        if any(not SHA256_RE.fullmatch(str(row.get(key, ""))) for key in REQUIRED_DIGESTS):
            continue
        eligible.append(row)
    selected = sorted(eligible, key=lambda row: str(row["category"]))[:2]
    if not selected:
        return {"status": "BLOCKED_NO_ELIGIBLE_PRODUCT",
                "selection_rule": "lexicographically first two explicit permission × identity intersections",
                "eligible_count": 0, "selected_categories": [],
                "selection_manifest_sha256": canonical_sha256([])}
    selected_public = [{"category": str(row["category"]),
                        "p0_source_commit": str(row["p0_source_commit"]),
                        **{key: str(row[key]) for key in REQUIRED_DIGESTS}}
                       for row in selected]
    return {"status": "FROZEN" if len(selected) == 2 else "BLOCKED_FEWER_THAN_TWO",
            "selection_rule": "lexicographically first two explicit permission × identity intersections",
            "eligible_count": len(eligible),
            "selected_categories": selected_public,
            "selection_manifest_sha256": canonical_sha256(selected_public)}
