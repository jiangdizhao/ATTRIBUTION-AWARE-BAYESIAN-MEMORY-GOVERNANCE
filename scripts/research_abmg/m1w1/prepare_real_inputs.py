"""Freeze source-side Real-IAD identities and a label-blind P0 query tape.

This stage reads only product/category, split, and image_path from the selected
Real-IAD JSON rows. It deliberately does not access anomaly_class, mask_path,
or defect_type. Those fields belong to the post-seal broker/evaluator stage.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(r"G:\dataset\realiad")
JSON_ROOT = ROOT / "jsons" / "realiad_jsons"
OUT_ROOT = Path(__file__).resolve().parents[3] / "outputs/research_abmg/m1w1/real_attempt_20261202_05"
PRODUCTS = ("porcelain_doll", "sim_card_set")
SUPPORT_SEED = 0
STREAM_SEED = 0
QUERY_SEED = 42
CAMERA = re.compile(r"_C([1-5])(?=_|\.)", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def stable_id(*parts: str) -> str:
    return sha256_bytes("\0".join(parts).encode("utf-8"))


def read_identity_records(product: str, split: str) -> tuple[str, list[dict[str, Any]]]:
    path = JSON_ROOT / f"{product}.json"
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8-sig"))
    meta = payload.get("meta") or {}
    prefix = str(meta.get("prefix") or product).strip("/\\")
    records: list[dict[str, Any]] = []
    for row in payload.get(split, []):
        relative = str(row.get("image_path") or "").replace("\\", "/").lstrip("/")
        match = CAMERA.search(Path(relative).name)
        if not relative or match is None:
            raise ValueError(f"Missing Real-IAD identity or C1-C5 camera token: {product}/{split}")
        camera = int(match.group(1))
        basename_offset = len(relative) - len(Path(relative).name)
        camera_start = basename_offset + match.start(1)
        camera_end = basename_offset + match.end(1)
        group_relative = relative[:camera_start] + "*" + relative[camera_end:]
        group_id = stable_id("realiad", product, split, group_relative)
        event_id = stable_id("realiad", product, split, relative)
        image_path = ROOT / "images" / prefix / Path(relative)
        records.append({
            "product": product,
            "split": split,
            "event_id": event_id,
            "group_id": group_id,
            "camera_id": camera,
            "relative_path": relative,
            "image_path": str(image_path),
        })
    return sha256_bytes(raw), records


def group_records(records: list[dict[str, Any]], *, product: str, split: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["group_id"]].append(record)
    for group_id, views in groups.items():
        cameras = sorted(int(row["camera_id"]) for row in views)
        if cameras != [1, 2, 3, 4, 5] or len({row["event_id"] for row in views}) != 5:
            raise ValueError(f"Real-IAD group is not exactly five unique cameras: {product}/{split}/{group_id}; cameras={cameras}; views={len(views)}")
        views.sort(key=lambda row: int(row["camera_id"]))
    return dict(groups)


def choose_one(rng: random.Random, views: list[dict[str, Any]]) -> dict[str, Any]:
    return views[rng.randrange(len(views))]


def write_json(path: Path, value: Any) -> str:
    payload = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def prepare_product(product: str) -> dict[str, Any]:
    train_sha, train_rows = read_identity_records(product, "train")
    test_sha, test_rows = read_identity_records(product, "test")
    train_groups = group_records(train_rows, product=product, split="train")
    test_groups = group_records(test_rows, product=product, split="test")
    if set(row["relative_path"] for row in train_rows) & set(row["relative_path"] for row in test_rows):
        raise ValueError(f"Train/test image identity overlap for {product}")

    role_rng = random.Random(SUPPORT_SEED)
    train_order = sorted(train_groups)
    role_rng.shuffle(train_order)
    if len(train_order) < 68:
        raise ValueError(f"Need 68 independent training groups for {product}; found {len(train_order)}")
    support_groups, c64_groups = train_order[:4], train_order[4:68]
    support_rows = [choose_one(role_rng, train_groups[group_id]) for group_id in support_groups]
    c64_rows = [choose_one(role_rng, train_groups[group_id]) for group_id in c64_groups]

    stream_rng = random.Random(STREAM_SEED)
    stream_order = sorted(test_groups)
    stream_rng.shuffle(stream_order)
    event_count = len(test_rows)
    query_count = math.floor(0.03 * event_count)
    # Keep query selection independent from the stream-order RNG. Reusing seed 0
    # made Python's shuffle/sample draw sequence align all queries at stream tail.
    tape_rng = random.Random(QUERY_SEED)
    chosen_groups = set(tape_rng.sample(sorted(test_groups), query_count))
    query_rows = []
    for group_id in stream_order:
        if group_id in chosen_groups:
            query_rows.append(choose_one(tape_rng, test_groups[group_id]))
    if len(query_rows) != query_count or len({row["group_id"] for row in query_rows}) != query_count:
        raise AssertionError("Label-blind tape violated its frozen group cap/count")
    stream_position = {group_id: index for index, group_id in enumerate(stream_order)}
    query_positions = [stream_position[row["group_id"]] for row in query_rows]
    query_deciles = [sum((position * 10) // len(stream_order) == decile
                         for position in query_positions) for decile in range(10)]
    if any(count == 0 for count in query_deciles):
        raise AssertionError("Independent label-blind tape did not cover every stream decile")

    all_image_paths = [Path(row["image_path"]) for row in [*support_rows, *c64_rows, *test_rows]]
    missing = [str(path) for path in all_image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Authorized selected product has missing image files: {len(missing)}")

    role_manifest = {
        "schema": "abmg.m1w1.real_roles.v1",
        "product": product,
        "dataset_root": str(ROOT),
        "json_sha256": {"train": train_sha, "test": test_sha},
        "support_seed": SUPPORT_SEED,
        "stream_seed": STREAM_SEED,
        "support": support_rows,
        "c64": c64_rows,
        "stream_group_order": [
            {"group_id": group_id, "views": test_groups[group_id]}
            for group_id in stream_order
        ],
    }
    tape = {
        "schema": "abmg.m1w1.label_blind_binary_tape.v1",
        "product": product,
        "seed": QUERY_SEED,
        "selection_method": "uniform object-group sample without replacement using independent query RNG; choose one uniform view per group",
        "stream_seed": STREAM_SEED,
        "budget": "floor(0.03 * test view count)",
        "test_view_count": event_count,
        "max_queries_per_group": 1,
        "query_count": query_count,
        "query_seed": QUERY_SEED,
        "query_stream_position_min": min(query_positions),
        "query_stream_position_max": max(query_positions),
        "query_stream_decile_counts": query_deciles,
        "queries": [
            {"event_id": row["event_id"], "group_id": row["group_id"],
             "camera_id": row["camera_id"]}
            for row in query_rows
        ],
    }
    role_sha = write_json(OUT_ROOT / product / "role_manifest.json", role_manifest)
    tape_sha = write_json(OUT_ROOT / product / "query_tape.json", tape)
    receipt = {
        "product": product,
        "train_views": len(train_rows),
        "train_groups": len(train_groups),
        "test_views": event_count,
        "test_groups": len(test_groups),
        "support_count": len(support_rows),
        "c64_count": len(c64_rows),
        "query_count": query_count,
        "query_seed": QUERY_SEED,
        "query_stream_position_min": min(query_positions),
        "query_stream_position_max": max(query_positions),
        "query_stream_decile_counts": query_deciles,
        "query_fraction_of_views": query_count / event_count,
        "max_queries_per_group": max(sum(row["group_id"] == item["group_id"] for row in query_rows)
                                      for item in query_rows) if query_rows else 0,
        "role_manifest_sha256": role_sha,
        "query_tape_sha256": tape_sha,
        "status": "IDENTITIES_AND_TAPE_FROZEN_LABEL_BLIND",
    }
    return receipt


def main() -> None:
    receipts = [prepare_product(product) for product in PRODUCTS]
    index = {
        "schema": "abmg.m1w1.real_input_freeze.v1",
        "protocol": "protocol_adapted_P0",
        "products": receipts,
        "labels_read": False,
        "mask_or_type_fields_read": False,
    }
    write_json(OUT_ROOT / "input_freeze_receipt.json", index)
    print(json.dumps(index, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
