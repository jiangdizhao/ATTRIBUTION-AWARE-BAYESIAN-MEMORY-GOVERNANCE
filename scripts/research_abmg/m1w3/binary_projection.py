"""Privileged ingress helper: project one already-authorized Binary value only."""
from __future__ import annotations

from collections.abc import Mapping

from .bcap_engine import BinaryFeedback


def project_binary_feedback(receipt: Mapping[str, object], *, position: int) -> BinaryFeedback:
    """Read only `binary_label`; do not pass this mixed receipt into B-cap."""
    if "binary_label" not in receipt:
        raise ValueError("The post-seal authorized Binary field is absent")
    label = receipt["binary_label"]
    if isinstance(label, bool) or label not in (0, 1):
        raise ValueError("Authorized Binary field must be 0 or 1")
    return BinaryFeedback(label=int(label), position=int(position))
