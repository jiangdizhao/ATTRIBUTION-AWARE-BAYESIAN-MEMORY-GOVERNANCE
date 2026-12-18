from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

import feedback_core as core

SEED = 20261218
SIZE_CYCLE = [(384, 288), (320, 416), (448, 304), (352, 352)]


@dataclass(frozen=True)
class SyntheticItem:
    item_id: str
    group_id: str
    image: Image.Image
    cue: str
    disruption_strength: float
    single_state: str
    point_role: str
    point_xy: tuple[int, int]
    reference_visible: str


@dataclass(frozen=True)
class SyntheticPair:
    pair_id: str
    order: int
    role: str
    left_item_id: str
    right_item_id: str
    comparison: str


def _base_texture(width: int, height: int, seed: int, fine: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 2.0, size=(height, width, 3))
    base = np.empty((height, width, 3), dtype=np.float32)
    base[:] = np.array([206.0, 205.0, 201.0], dtype=np.float32)
    base += noise.astype(np.float32)
    image = Image.fromarray(np.uint8(np.clip(base, 0, 255)), "RGB")
    draw = ImageDraw.Draw(image)
    spacing = 12 if fine else 18
    for y in range(8, height, spacing):
        draw.line((0, y, width, y), fill=(115, 119, 119), width=2 if fine else 3)
        draw.line((0, y + 3, width, y + 3), fill=(232, 231, 226), width=1)
    return image


def _make_item(item_id: str, cue: str, strength: float, state: str, point_role: str,
               seed: int, size: tuple[int, int], reference_visible: str = "yes") -> SyntheticItem:
    width, height = size
    image = _base_texture(width, height, seed, fine=(seed % 2 == 0))
    draw = ImageDraw.Draw(image)
    px, py = width // 2, height // 2
    if cue in {"normal_seam", "structural_seam"}:
        draw.line((px, 24, px, height - 24), fill=(76, 78, 79), width=7 if strength > 0.6 else 4)
        draw.line((px + 5, 24, px + 5, height - 24), fill=(238, 236, 230), width=2)
    elif cue.startswith("transverse") or cue.startswith("similar"):
        band = max(2, int(2 + strength * 14))
        y0 = py - max(8, int(10 + strength * 20))
        y1 = py + max(8, int(10 + strength * 20))
        draw.rectangle((px - band, y0, px + band, y1), fill=(205, 204, 200))
        if strength >= 0.25:
            draw.line((px - band, y0 + 2, px - band + 2, y1 - 3), fill=(142, 141, 136), width=1)
        if strength >= 0.45:
            draw.line((px + band - 1, y0 + 3, px + band, y1 - 2), fill=(237, 233, 226), width=2)
    elif cue == "shallow_scratch":
        draw.line((px - 42, py + 22, px + 47, py - 21), fill=(155, 152, 146), width=2)
        draw.line((px - 42, py + 24, px + 47, py - 19), fill=(236, 233, 226), width=1)
    elif cue == "aligned_shallow_line":
        draw.line((px - 48, py, px + 48, py), fill=(177, 175, 169), width=1)
    elif cue == "flat_reference":
        draw.rectangle((px - 55, py - 50, px + 55, py + 50), fill=(208, 207, 203))
    elif cue == "parallel_fine":
        draw.line((px - 56, py + 4, px + 56, py + 4), fill=(167, 165, 160), width=1)
    return SyntheticItem(item_id, f"group-{item_id}", image, cue, float(strength),
                         state, point_role, (px, py), reference_visible)


def build_fixture(seed: int = SEED) -> tuple[dict[str, SyntheticItem], list[SyntheticPair], dict[str, Any]]:
    rng = random.Random(seed)
    specs = [
        ("normal_seam", .82, "absent_assessable", "confirmed_confusable_region", "yes"),
        ("shallow_scratch", .24, "present", "abrasion_candidate", "yes"),
        ("transverse_strong", .90, "present", "abrasion_candidate", "yes"),
        ("transverse_medium", .62, "present", "abrasion_candidate", "yes"),
        ("transverse_close_a", .52, "absent_assessable", "confirmed_confusable_region", "yes"),
        ("transverse_close_b", .50, "present", "abrasion_candidate", "yes"),
        ("aligned_shallow_line", .08, "present", "abrasion_candidate", "yes"),
        ("transverse_mild", .36, "absent_assessable", "confirmed_confusable_region", "yes"),
        ("flat_reference", .18, "unobservable_or_uncertain", "unknown", "no"),
        ("transverse_mild", .35, "present", "abrasion_candidate", "yes"),
        ("structural_seam", .74, "absent_assessable", "confirmed_confusable_region", "yes"),
        ("transverse_low", .28, "present", "abrasion_candidate", "yes"),
        ("transverse_high", .86, "present", "abrasion_candidate", "yes"),
        ("similar_a", .48, "present", "abrasion_candidate", "yes"),
        ("similar_b", .47, "absent_assessable", "confirmed_confusable_region", "yes"),
        ("parallel_fine", .02, "absent_assessable", "unknown", "yes"),
    ]
    items: dict[str, SyntheticItem] = {}
    for index, (cue, strength, state, point_role, visible) in enumerate(specs):
        item_id = f"syn-{index + 1:03d}"
        items[item_id] = _make_item(item_id, cue, strength, state, point_role,
                                     seed + index * 17, SIZE_CYCLE[index % len(SIZE_CYCLE)], visible)
    raw_pairs = [
        ("pair-01", "syn-001", "syn-002", "left_stronger", "development"),
        ("pair-02", "syn-003", "syn-004", "left_stronger", "development"),
        ("pair-03", "syn-005", "syn-006", "similar", "development"),
        ("pair-04", "syn-007", "syn-008", "right_stronger", "development"),
        ("pair-05", "syn-009", "syn-010", "left_stronger", "development"),
        ("pair-06", "syn-011", "syn-012", "unjudgeable", "development"),
        ("pair-07", "syn-013", "syn-014", "left_stronger", "held_out"),
        ("pair-08", "syn-015", "syn-016", "right_stronger", "held_out"),
    ]
    order = list(range(8))
    rng.shuffle(order)
    order_by_index = {index: position + 1 for position, index in enumerate(order)}
    pairs: list[SyntheticPair] = []
    truth: dict[str, Any] = {
        "schema": "a_ii_0.synthetic_truth.local.v1",
        "single_states": {}, "strengths": {}, "cue_types": {}, "comparisons": {},
    }
    for index, (pair_id, left_id, right_id, comparison, role) in enumerate(raw_pairs):
        if index != 0 and rng.random() < 0.5:
            left_id, right_id = right_id, left_id
            comparison = {"left_stronger": "right_stronger", "right_stronger": "left_stronger",
                          "similar": "similar", "unjudgeable": "unjudgeable"}[comparison]
        pairs.append(SyntheticPair(pair_id, order_by_index[index], role, left_id, right_id, comparison))
    pairs.sort(key=lambda pair: pair.order)
    for item in items.values():
        truth["single_states"][item.item_id] = item.single_state
        truth["strengths"][item.item_id] = item.disruption_strength
        truth["cue_types"][item.item_id] = item.cue
    for pair in pairs:
        truth["comparisons"][pair.pair_id] = pair.comparison
    return items, pairs, truth


def _write_once_or_compare(path: Path, value: dict[str, Any]) -> None:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"frozen synthetic artifact differs: {path.name}")
    else:
        core.write_once(path, payload)


def save_fixture(run_dir: Path, *, seed: int = SEED) -> tuple[dict[str, SyntheticItem], list[SyntheticPair]]:
    items, pairs, truth = build_fixture(seed)
    image_dir = run_dir / "synthetic_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    item_rows = []
    for item in items.values():
        path = image_dir / f"{item.item_id}.png"
        from io import BytesIO
        buffer = BytesIO()
        item.image.save(buffer, format="PNG", optimize=False)
        image_bytes = buffer.getvalue()
        if path.exists():
            if core.sha256_file(path) != core.sha256_bytes(image_bytes):
                raise FileExistsError(f"existing synthetic image differs: {path.name}")
        else:
            core.write_once(path, image_bytes)
        geom = core.canonical_geometry(*item.image.size)
        point = core.point_record(*item.point_xy, geom)
        item_rows.append({
            "item_id": item.item_id, "object_group_id": item.group_id,
            "synthetic_path": str(path), "image_sha256": core.sha256_file(path),
            "width": item.image.width, "height": item.image.height,
            "point_x_px": point["point_x_px"], "point_y_px": point["point_y_px"],
            "point_x_norm_center": point["point_x_norm_center"],
            "point_y_norm_center": point["point_y_norm_center"],
            "reference_texture_visible": item.reference_visible,
            "feature_role": "development" if any(p.role == "development" and item.item_id in (p.left_item_id, p.right_item_id) for p in pairs) else "held_out",
        })
    pair_rows = [{
        "pair_id": p.pair_id, "presentation_order": p.order, "study_role": p.role,
        "left_item_id": p.left_item_id, "right_item_id": p.right_item_id,
        "left_object_group_id": items[p.left_item_id].group_id,
        "right_object_group_id": items[p.right_item_id].group_id,
        "revision": 0, "presentation_kind": "FIRST",
    } for p in pairs]
    _write_once_or_compare(run_dir / "synthetic_input_manifest.json", {
        "schema": "a_ii_0.synthetic_input.v1", "seed": seed, "items": item_rows, "pairs": pair_rows,
        "roles": {"development_pair_ids": [p.pair_id for p in pairs if p.role == "development"],
                  "held_out_pair_ids": [p.pair_id for p in pairs if p.role == "held_out"]},
    })
    _write_once_or_compare(run_dir / "synthetic_truth_local.json", truth)
    return items, pairs
