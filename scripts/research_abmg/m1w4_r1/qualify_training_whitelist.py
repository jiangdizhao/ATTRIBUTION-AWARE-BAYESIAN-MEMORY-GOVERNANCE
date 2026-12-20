"""Metadata-only qualification for an ABMG M1-W4-R1 normal whitelist.

The source JSON is scanned structurally. Only train-row identity fields and
the normal-class marker are decoded. No image, feature, mask, type, or test
label is opened by this script.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


PRODUCTS = ("porcelain_doll", "sim_card_set")
CAMERA = re.compile(r"_C([1-5])(?=_|\.)", re.IGNORECASE)
ROW_FIELDS = {
    "image_path", "anomaly_class", "physical_id", "object_id", "sample_key",
    "sample_id", "role", "source_role", "duplicate_of", "duplicate_group_id",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def peak_working_set_bytes() -> int | None:
    if os.name != "nt":
        return None

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    try:
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    except (AttributeError, OSError):
        return None


def ws(data: Any, pos: int) -> int:
    while pos < len(data) and data[pos] in b" \t\r\n":
        pos += 1
    return pos


def string_end(data: Any, pos: int) -> int:
    if data[pos] != 34:
        raise ValueError("expected JSON string")
    pos += 1
    while pos < len(data):
        byte = data[pos]
        if byte == 92:
            pos += 2
        elif byte == 34:
            return pos + 1
        else:
            pos += 1
    raise ValueError("unterminated JSON string")


def value_end(data: Any, pos: int) -> int:
    pos = ws(data, pos)
    if pos >= len(data):
        raise ValueError("missing JSON value")
    first = data[pos]
    if first == 34:
        return string_end(data, pos)
    if first in (123, 91):
        stack = [125 if first == 123 else 93]
        pos += 1
        in_string = False
        while pos < len(data) and stack:
            byte = data[pos]
            if in_string:
                if byte == 92:
                    pos += 2
                    continue
                if byte == 34:
                    in_string = False
                pos += 1
                continue
            if byte == 34:
                in_string = True
            elif byte == 123:
                stack.append(125)
            elif byte == 91:
                stack.append(93)
            elif byte in (125, 93):
                if byte != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            pos += 1
        if stack:
            raise ValueError("unterminated JSON container")
        return pos
    while pos < len(data) and data[pos] not in b",}] \t\r\n":
        pos += 1
    return pos


def selected_object(data: Any, start: int, wanted: set[str]) -> dict[str, Any]:
    pos = ws(data, start)
    if data[pos] != 123:
        raise ValueError("expected JSON object")
    pos += 1
    result: dict[str, Any] = {}
    while True:
        pos = ws(data, pos)
        if data[pos] == 125:
            return result
        key_end = string_end(data, pos)
        key = json.loads(bytes(data[pos:key_end]).decode("utf-8"))
        pos = ws(data, key_end)
        if data[pos] != 58:
            raise ValueError("expected colon in JSON object")
        start_value = ws(data, pos + 1)
        end_value = value_end(data, start_value)
        if key in wanted:
            result[str(key)] = json.loads(bytes(data[start_value:end_value]).decode("utf-8"))
        pos = ws(data, end_value)
        if data[pos] == 44:
            pos += 1
        elif data[pos] == 125:
            return result
        else:
            raise ValueError("malformed JSON object")


def selected_array(data: Any, start: int, wanted: set[str]) -> tuple[list[dict[str, Any]], int]:
    pos = ws(data, start)
    if data[pos] != 91:
        raise ValueError("expected JSON array")
    pos += 1
    rows: list[dict[str, Any]] = []
    while True:
        pos = ws(data, pos)
        if data[pos] == 93:
            return rows, pos + 1
        row_end = value_end(data, pos)
        if data[ws(data, pos)] != 123:
            raise ValueError("expected object in train array")
        rows.append(selected_object(data, pos, wanted))
        pos = ws(data, row_end)
        if data[pos] == 44:
            pos += 1
        elif data[pos] == 93:
            return rows, pos + 1
        else:
            raise ValueError("malformed train array")


def read_train_projection(path: Path) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    with path.open("rb") as stream:
        mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            pos = 3 if mapped[:3] == b"\xef\xbb\xbf" else 0
            pos = ws(mapped, pos)
            if mapped[pos] != 123:
                raise ValueError("source root must be a JSON object")
            pos += 1
            meta: dict[str, Any] = {}
            while True:
                pos = ws(mapped, pos)
                if mapped[pos] == 125:
                    break
                key_end = string_end(mapped, pos)
                key = json.loads(bytes(mapped[pos:key_end]).decode("utf-8"))
                pos = ws(mapped, key_end)
                if mapped[pos] != 58:
                    raise ValueError("malformed source root")
                start = ws(mapped, pos + 1)
                if key == "meta":
                    end = value_end(mapped, start)
                    meta = selected_object(mapped, start, {"normal_class", "prefix"})
                elif key == "train":
                    if not meta:
                        raise ValueError("normal-class metadata must precede the train split")
                    rows, _ = selected_array(mapped, start, ROW_FIELDS)
                    projection_sha = sha256_bytes(canonical_bytes({"meta": meta, "train": rows}))
                    return projection_sha, meta, rows
                elif key == "test":
                    raise ValueError("test split precedes train split; fail closed without scanning it")
                else:
                    raise ValueError("unexpected root field before train split; fail closed")
                pos = ws(mapped, end)
                if mapped[pos] == 44:
                    pos += 1
                elif mapped[pos] == 125:
                    break
                else:
                    raise ValueError("malformed source root delimiter")
            raise ValueError("train split missing")
        finally:
            mapped.close()


def normalize_relative(value: str) -> str:
    relative = str(value).replace("\\", "/").lstrip("/")
    path = PurePosixPath(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        return ""
    return path.as_posix()


def group_key(relative: str) -> tuple[str, int] | None:
    name = PurePosixPath(relative).name
    match = CAMERA.search(name)
    if match is None:
        return None
    offset = len(relative) - len(name)
    start = offset + match.start(1)
    end = offset + match.end(1)
    return relative[:start] + "*" + relative[end:], int(match.group(1))


def group_digest(product: str, key: str) -> str:
    return sha256_bytes(("realiad\0" + product + "\0" + key).encode("utf-8"))


def roles_from_manifest(path: Path, product: str) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {"support": set(), "c64_legacy_calibration": set(), "test": set(),
           "parameter_selection": set()}
    if payload.get("product") != product:
        raise ValueError("role manifest product mismatch")
    for role in ("support", "c64"):
        out_role = "support" if role == "support" else "c64_legacy_calibration"
        for row in payload.get(role, []):
            relative = normalize_relative(row.get("relative_path", ""))
            parsed = group_key(relative) if relative else None
            if parsed is not None:
                out[out_role].add(parsed[0])
    for group in payload.get("stream_group_order", []):
        for row in group.get("views", []):
            relative = normalize_relative(row.get("relative_path", ""))
            parsed = group_key(relative) if relative else None
            if parsed is not None:
                out["test"].add(parsed[0])
    out["parameter_selection"].update(out["c64_legacy_calibration"])
    out["parameter_selection"].update(out["test"])
    return out


def collect_known_roles(role_root: Path, product: str) -> tuple[dict[str, set[str]], list[str]]:
    union = {"support": set(), "c64_legacy_calibration": set(), "test": set(),
             "parameter_selection": set()}
    sources = []
    for run_dir in sorted(role_root.glob("real_attempt_*")):
        manifest = run_dir / product / "role_manifest.json"
        if not manifest.is_file():
            continue
        roles = roles_from_manifest(manifest, product)
        for name in union:
            union[name].update(roles[name])
        sources.append(run_dir.name)
    return union, sources


def inspect_product(product: str, source_json_root: Path, role_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = source_json_root / f"{product}.json"
    projection_sha, meta, rows = read_train_projection(source)
    normal_class = str(meta.get("normal_class") or "")
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    malformed = 0
    raw_paths: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        relative = normalize_relative(str(row.get("image_path") or ""))
        parsed = group_key(relative) if relative else None
        if parsed is None:
            malformed += 1
            continue
        key, camera_id = parsed
        projected = {
            "camera_id": camera_id,
            "relative_path": relative,
            "normal_status": (
                "NORMAL" if normal_class and row.get("anomaly_class") == normal_class
                else "NON_NORMAL" if normal_class and "anomaly_class" in row
                else "UNKNOWN"
            ),
            "identity_fields": {
                name: row[name] for name in ("physical_id", "object_id", "sample_key", "sample_id")
                if name in row
            },
            "source_role_fields": {
                name: row[name] for name in ("role", "source_role") if name in row
            },
            "duplicate_reference": row.get("duplicate_of"),
            "duplicate_group_id": row.get("duplicate_group_id"),
        }
        candidates[key].append(projected)
        raw_paths[relative].add(key)

    roles, role_sources = collect_known_roles(role_root, product)
    explicit_identity_to_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
    explicit_duplicate_keys: set[str] = set()
    for key, views in candidates.items():
        for view in views:
            for field, value in view["identity_fields"].items():
                if value not in (None, ""):
                    explicit_identity_to_keys[(field, str(value))].add(key)
            if view["duplicate_reference"] not in (None, "", False):
                explicit_duplicate_keys.add(key)
    alias_duplicate_keys = set()
    for keys in explicit_identity_to_keys.values():
        if len(keys) > 1:
            alias_duplicate_keys.update(keys)
    duplicate_group_to_keys: dict[str, set[str]] = defaultdict(set)
    for key, views in candidates.items():
        for view in views:
            duplicate_group = view["duplicate_group_id"]
            if duplicate_group not in (None, ""):
                duplicate_group_to_keys[str(duplicate_group)].add(key)
    for keys in duplicate_group_to_keys.values():
        if len(keys) > 1:
            alias_duplicate_keys.update(keys)
    duplicate_path_keys = {key for keys in raw_paths.values() if len(keys) > 1 for key in keys}
    duplicate_keys = explicit_duplicate_keys | alias_duplicate_keys | duplicate_path_keys

    role_counts = {name: 0 for name in roles}
    private_rows = []
    for key, views in sorted(candidates.items()):
        view_ids = [int(row["camera_id"]) for row in views]
        complete = sorted(view_ids) == [1, 2, 3, 4, 5] and len(set(view_ids)) == 5
        normals = [row["normal_status"] for row in views]
        normal = "NORMAL" if all(value == "NORMAL" for value in normals) else (
            "UNKNOWN" if "UNKNOWN" in normals else "NON_NORMAL"
        )
        role_hits = sorted(name for name, values in roles.items() if key in values)
        for name in role_hits:
            role_counts[name] += 1
        known_duplicate = key in duplicate_keys
        identity_values = {name: sorted({str(v["identity_fields"][name]) for v in views
                                         if name in v["identity_fields"] and v["identity_fields"][name] not in (None, "")})
                           for name in ("physical_id", "object_id", "sample_key", "sample_id")}
        identity_field_present = any(identity_values.values())
        identity_consistent = identity_field_present and all(len(values) <= 1 for values in identity_values.values())
        physical_id_values = identity_values["physical_id"]
        physical_identity_verified = (
            len(physical_id_values) == 1 and
            all("physical_id" in view["identity_fields"] and
                str(view["identity_fields"]["physical_id"]) == physical_id_values[0]
                for view in views)
        )
        source_roles = sorted({str(value).strip().lower()
                               for view in views for value in view["source_role_fields"].values()
                               if value not in (None, "")})
        source_role_valid = all(value in {"train", "training", "normal"} for value in source_roles)
        local_status = "UNKNOWN_NO_LEGAL_PROJECTION"  # Other protected-role sets are not opened.
        record = {
            "registered_identity_key": key,
            "registered_identity_sha256": group_digest(product, key),
            "views": sorted(views, key=lambda row: int(row["camera_id"])),
            "explicit_identity_values": identity_values,
            "explicit_identity_field_present": identity_field_present,
            "identity_consistent": identity_consistent,
            "physical_artifact_identity_verified": physical_identity_verified,
            "source_role_values": source_roles,
            "source_role_valid": source_role_valid,
            "normal_status": normal,
            "complete_c1_c5": complete,
            "role_overlaps": role_hits,
            "known_duplicate_or_alias": known_duplicate,
            "image_content_duplicate_status": "UNKNOWN_NO_TRAIN_IMAGE_HASH_OR_PROJECTION",
            "other_protected_role_status": local_status,
            "known_role_clear_registered_group": (
                source_role_valid and normal == "NORMAL" and complete and not role_hits and not known_duplicate
            ),
            "preliminary_eligible_before_unprojected_protected_roles": (
                physical_identity_verified and identity_consistent and source_role_valid and
                normal == "NORMAL" and complete and not role_hits and not known_duplicate
            ),
            "final_eligible": False,
            "exclusion_reason": (
                "OTHER_PROTECTED_ROLE_OVERLAP_UNKNOWN_NO_LEGAL_PROJECTION"
                if physical_identity_verified and identity_consistent and source_role_valid and
                   normal == "NORMAL" and complete and not role_hits and not known_duplicate
                else "IDENTITY_NORMAL_VIEW_ROLE_OR_DUPLICATE_GATE_FAILED"
            ),
        }
        private_rows.append(record)

    summary = {
        "product": product,
        "training_metadata_projection_sha256": projection_sha,
        "train_row_count": len(rows),
        "normal_class_marker_present": "normal_class" in meta,
        "normal_train_rows": sum(row.get("anomaly_class") == normal_class for row in rows),
        "malformed_or_unmapped_rows": malformed,
        "registered_group_count": len(candidates),
        "registered_path_group_count": len(candidates),
        "explicit_identity_field_group_count": sum(row["explicit_identity_field_present"] for row in private_rows),
        "explicit_physical_id_field_present": any(
            "physical_id" in row and row["physical_id"] not in (None, "")
            for group in candidates.values() for row in group
        ),
        "physical_identity_verified_group_count": sum(
            row["physical_artifact_identity_verified"] for row in private_rows
        ),
        "complete_c1_c5_group_count": sum(
            sorted(int(v["camera_id"]) for v in group) == [1, 2, 3, 4, 5] and
            len({int(v["camera_id"]) for v in group}) == 5
            for group in candidates.values()
        ),
        "complete_normal_c1_c5_group_count": sum(
            row["complete_c1_c5"] and row["normal_status"] == "NORMAL"
            for row in private_rows
        ),
        "role_manifest_sources": role_sources,
        "support_overlap_group_count": role_counts["support"],
        "c64_overlap_group_count": role_counts["c64_legacy_calibration"],
        "old_calibration_overlap_group_count": role_counts["c64_legacy_calibration"],
        "test_overlap_group_count": role_counts["test"],
        "parameter_selection_overlap_group_count": role_counts["parameter_selection"],
        "additional_parameter_selection_role_status": "UNKNOWN_NO_SEPARATE_LEGAL_PROJECTION",
        "unconfirmed_parameter_selection_registered_groups": sum(
            row["known_role_clear_registered_group"] for row in private_rows
        ),
        "other_protected_role_overlap_group_count": "UNKNOWN_NO_LEGAL_PROJECTION",
        "unconfirmed_other_protected_role_registered_groups": sum(
            row["known_role_clear_registered_group"] for row in private_rows
        ),
        "image_content_duplicate_status": "UNKNOWN_NO_TRAIN_IMAGE_HASH_OR_PROJECTION",
        "unconfirmed_image_duplicate_registered_groups": sum(
            row["known_role_clear_registered_group"] for row in private_rows
        ),
        "known_duplicate_or_alias_group_count": len(duplicate_keys),
        "known_role_clear_registered_group_count": sum(
            row["known_role_clear_registered_group"] for row in private_rows
        ),
        "preliminary_eligible_before_unprojected_protected_roles": sum(
            row["preliminary_eligible_before_unprojected_protected_roles"] for row in private_rows
        ),
        "final_calibration_eligible_group_count": 0,
        "minimum_sample_gate_n9_met": False,
        "stop_reason": "PHYSICAL_IDENTITY_NOT_VERIFIED_AND_OTHER_ROLE_AND_IMAGE_DUPLICATE_PROJECTIONS_UNKNOWN",
    }
    private = {
        "schema": "abmg.m1w4_r1.private_qualification_whitelist.v1",
        "privacy": "local-only",
        "product": product,
        "training_metadata_projection_sha256": projection_sha,
        "selection_rule": "all confirmed physical-ID normal complete C1-C5 groups passing known roles and duplicate exclusions",
        "other_protected_role_projection_available": False,
        "groups": private_rows,
        "summary": summary,
    }
    private["whitelist_sha256"] = sha256_bytes(canonical_bytes(private))
    return summary, private


def main() -> None:
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json-root", type=Path, required=True)
    parser.add_argument("--role-root", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    private_products = {}
    for product in PRODUCTS:
        summary, private = inspect_product(product, args.source_json_root, args.role_root)
        summaries.append(summary)
        private_products[product] = private
    payload = {
        "schema": "abmg.m1w4_r1.private_training_qualification.v1",
        "privacy": "local-only",
        "products": private_products,
        "safe_summary": [
            {key: value for key, value in row.items()
             if key not in {"training_metadata_projection_sha256", "role_manifest_sources"}}
            for row in summaries
        ],
    }
    payload["execution_resources"] = {
        "conda_environment": "torch",
        "python_version": platform.python_version(),
        "gpu_seconds": 0,
        "process_cpu_seconds": round(time.process_time() - started_cpu, 6),
        "wall_seconds": round(time.perf_counter() - started_wall, 6),
        "peak_working_set_bytes": peak_working_set_bytes(),
        "model_loaded": False,
        "image_bytes_read": 0,
        "feature_bytes_read": 0,
        "state_restore_executed": False,
    }
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        encoded = canonical_bytes(payload) + b"\n"
        payload["execution_resources"]["new_private_output_bytes"] = len(encoded)
    args.private_output.write_bytes(canonical_bytes(payload) + b"\n")
    print(json.dumps({"status": "QUALIFICATION_STOPPED_BEFORE_FEATURES_OR_STATE_RESTORE",
                      "products": [
                          {key: value for key, value in row.items()
                           if key not in {"training_metadata_projection_sha256", "role_manifest_sources"}}
                          for row in summaries
                      ],
                      "execution_resources": payload["execution_resources"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
