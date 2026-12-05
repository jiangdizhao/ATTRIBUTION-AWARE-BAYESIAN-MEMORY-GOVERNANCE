"""Execute the frozen LP-M1-W1-R1 Real-IAD P0 protocol adaptation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

try:  # support both `python -m scripts.research_abmg.m1w1...` and direct execution
    from .core import (CandidateTemplate, CorrectionMemory, EvidenceAdmissionAdapter,
                       RichEvidence, audit_mask_file, canonical_sha256)
    from .native_writer import prepare_native_candidates
    from . import native_runtime as native
except ImportError:  # pragma: no cover - direct script entry point
    from core import (CandidateTemplate, CorrectionMemory, EvidenceAdmissionAdapter,
                      RichEvidence, audit_mask_file, canonical_sha256)
    from native_writer import prepare_native_candidates
    import native_runtime as native


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RUN_ROOT = WORKSPACE / "outputs/research_abmg/m1w1/real_attempt_20261202_05"
PRODUCTS = ("porcelain_doll", "sim_card_set")
JSON_ROOT = Path(r"G:\dataset\realiad\jsons\realiad_jsons")
DATA_ROOT = Path(r"G:\dataset\realiad")
GPU_CEILING_SECONDS = 8 * 60 * 60
BRANCHES = ("B0", "B1", "B2")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> str:
    data = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return sha256_bytes(data)


def append_jsonl(path: Path, value: Any) -> str:
    data = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_bytes(data)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sync_cuda(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(torch_module: Any, function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    sync_cuda(torch_module)
    return result, time.perf_counter() - started


def label_from_anomaly_class(value: Any, normal_class: str) -> int:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Authorized Real-IAD anomaly_class is missing for a selected identity")
    return 0 if value == normal_class else 1


def validate_training_roles(product: str, role_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Read only the 68 selected train labels to validate Support/C64 normal roles."""
    json_path = JSON_ROOT / f"{product}.json"
    expected_sha = role_manifest["json_sha256"]["train"]
    payload_bytes = json_path.read_bytes()
    if sha256_bytes(payload_bytes) != expected_sha:
        raise RuntimeError(f"Selected training identity source changed after tape freeze: {product}")
    payload = json.loads(payload_bytes.decode("utf-8-sig"))
    normal_class = str((payload.get("meta") or {}).get("normal_class") or "OK")
    selected = list(role_manifest["support"]) + list(role_manifest["c64"])
    wanted = {str(row["relative_path"]) for row in selected}
    found: dict[str, int] = {}
    for row in payload.get("train", []):
        relative = str(row.get("image_path") or "").replace("\\", "/").lstrip("/")
        if relative not in wanted:
            continue
        # Only the selected normal role is inspected here; Type/Mask are untouched.
        binary = label_from_anomaly_class(row.get("anomaly_class"), normal_class)
        found[relative] = binary
    if set(found) != wanted or any(found.values()):
        raise RuntimeError(f"Frozen Support/C64 role identities are incomplete or not normal: {product}")
    return {"product": product, "selected_training_records": len(found),
            "support_records": len(role_manifest["support"]),
            "c64_records": len(role_manifest["c64"]),
            "all_selected_records_normal": True,
            "selected_labels_read": len(found), "unselected_training_labels_read": 0}


class SealedLabelBroker:
    """Lazy query broker; a test Binary label is read only after its group seal."""
    def __init__(self, product: str, role_manifest: Mapping[str, Any],
                 query_tape: Mapping[str, Any]):
        self.product = product
        self.role_manifest = role_manifest
        self.json_path = JSON_ROOT / f"{product}.json"
        self.expected_sha = str(role_manifest["json_sha256"]["test"])
        self.query_ids = {str(row["event_id"]) for row in query_tape["queries"]}
        self.identity_by_event = {
            str(view["event_id"]): view
            for group in role_manifest["stream_group_order"] for view in group["views"]
        }
        self.disclosed: set[str] = set()
        self.receipts: list[dict[str, Any]] = []

    def disclose(self, event_id: str, *, group_seal: Mapping[str, Any],
                 image_size: tuple[int, int], top_ids: Sequence[int]) -> dict[str, Any]:
        if event_id not in self.query_ids or event_id in self.disclosed:
            raise RuntimeError("Broker event is not on the frozen tape or was disclosed twice")
        if group_seal.get("status") != "SEALED_BEFORE_FEEDBACK" or len(str(group_seal.get("group_seal_sha256", ""))) != 64:
            raise RuntimeError("Binary feedback requested before durable group seal")
        identity = self.identity_by_event[event_id]
        if identity["group_id"] != group_seal["group_id"]:
            raise RuntimeError("Query identity is not a member of the sealed group")
        payload_bytes = self.json_path.read_bytes()
        if sha256_bytes(payload_bytes) != self.expected_sha:
            raise RuntimeError(f"Test label source changed after tape freeze: {self.product}")
        payload = json.loads(payload_bytes.decode("utf-8-sig"))
        meta = payload.get("meta") or {}
        normal_class = str(meta.get("normal_class") or "OK")
        relative = str(identity["relative_path"])
        matched = None
        for row in payload.get("test", []):
            path = str(row.get("image_path") or "").replace("\\", "/").lstrip("/")
            if path == relative:
                matched = row
                break
        if matched is None:
            raise RuntimeError("Frozen query identity is absent from its Real-IAD test source")
        anomaly_class = matched.get("anomaly_class")
        label = label_from_anomaly_class(anomaly_class, normal_class)
        result: dict[str, Any] = {
            "event_id": event_id, "group_id": identity["group_id"],
            "binary_label": label, "group_seal_sha256": group_seal["group_seal_sha256"],
            "feedback_revealed_after_seal": True,
            "rich": None,
        }
        if label == 1:
            # These fields are accessed only for a queried Defect after its seal.
            type_value = str(anomaly_class)
            mask_relative = str(matched.get("mask_path") or "").replace("\\", "/").lstrip("/")
            prefix = str(meta.get("prefix") or self.product).strip("/\\")
            mask_path = (DATA_ROOT / "images" / prefix / Path(mask_relative)) if mask_relative else None
            audit = audit_mask_file(mask_path, image_size=image_size)
            mask_sha = (file_sha(mask_path) if mask_path is not None and mask_path.is_file() else None)
            coverage = {index: float(value) for index, value in enumerate(audit.grid_coverage)}
            patch_bindings = ({index: (type_value,) for index, value in coverage.items() if value > 0.0}
                              if audit.valid else {})
            rich = RichEvidence(
                mask_status=audit.status,
                patch_coverage=coverage if audit.valid else {},
                type_revealed=bool(type_value),
                defect_types=(type_value,) if type_value else (),
                patch_type_bindings=patch_bindings)
            result["rich"] = rich
            result["type_value"] = type_value
            result["type_source"] = "queried_test_anomaly_class"
            result["mask_audit"] = {
                "status": audit.status, "reason": audit.reason,
                "width": audit.width, "height": audit.height,
                "positive_pixels": audit.positive_pixels,
                "positive_patch_count": sum(value > 0.0 for value in coverage.values()),
                "patch_coverage_sum": float(sum(coverage.values())),
                "top32_positive_overlap": sum(
                    float(coverage.get(int(patch), 0.0)) > 0.0 for patch in top_ids),
                "top32_coverage_sum": float(sum(coverage.get(int(patch), 0.0) for patch in top_ids)),
                "mask_path_sha256": mask_sha,
                "mask_source": "queried_defect_only",
            }
        self.disclosed.add(event_id)
        self.receipts.append(result)
        return result

    def evaluate_binary_labels_after_seal(self, *, final_seal: Mapping[str, Any]) -> dict[str, int]:
        if final_seal.get("status") != "SEALED_COMPLETE":
            raise RuntimeError("Evaluator labels remain sealed until the full stream seal exists")
        payload_bytes = self.json_path.read_bytes()
        if sha256_bytes(payload_bytes) != self.expected_sha:
            raise RuntimeError(f"Evaluator label source changed after tape freeze: {self.product}")
        payload = json.loads(payload_bytes.decode("utf-8-sig"))
        normal_class = str((payload.get("meta") or {}).get("normal_class") or "OK")
        event_by_relative = {
            str(view["relative_path"]): str(view["event_id"])
            for group in self.role_manifest["stream_group_order"] for view in group["views"]
        }
        truth: dict[str, int] = {}
        for row in payload.get("test", []):
            relative = str(row.get("image_path") or "").replace("\\", "/").lstrip("/")
            event_id = event_by_relative.get(relative)
            if event_id is None:
                raise RuntimeError("Sealed evaluator source contains an unregistered test identity")
            # Convert anomaly_class immediately to Binary; do not retain or report unqueried Type.
            truth[event_id] = label_from_anomaly_class(row.get("anomaly_class"), normal_class)
        if set(truth) != set(event_by_relative.values()):
            raise RuntimeError("Post-seal Binary evaluator projection is incomplete")
        return truth


def candidate_templates(c0: Mapping[str, Any]) -> tuple[CandidateTemplate, ...]:
    output = []
    for patch_id, feature, d_n in zip(c0["top_ids"], c0["top_features"], c0["top_d_n"]):
        output.append(CandidateTemplate(
            patch_id=int(patch_id), feature=tuple(map(float, feature)),
            native_gate_passed=True, beta_abs=0.0, radius=0.10, kappa=1.0,
            d_n=float(d_n)))
    return tuple(output)


def outcome_name(label: int, c0_score: float, theta0: float) -> str:
    prediction = int(float(c0_score) >= float(theta0))
    return {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[(int(label), prediction)]


def numeric_native_digest(codebook: Any) -> str:
    digest = hashlib.sha256()
    digest.update(str(codebook.size()).encode("ascii"))
    for name in ("protos", "beta", "radius", "kappa", "count", "last_step"):
        tensor = getattr(codebook, name)[:codebook.size()].detach().to("cpu").contiguous()
        digest.update(name.encode("ascii") + b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii") + b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def numeric_memory_digest(memory: CorrectionMemory) -> str:
    state = [{"feature": anchor.feature.astype(np.float32).tolist(),
              "beta": float(anchor.beta), "radius": float(anchor.radius),
              "kappa": float(anchor.kappa), "count": int(anchor.count),
              "last_step": int(anchor.last_step)} for anchor in memory.anchors]
    return canonical_sha256(state)


def native_memory_max_error(memory: CorrectionMemory, codebook: Any) -> float:
    anchors = memory.anchors
    if len(anchors) != codebook.size():
        return float("inf")
    if not anchors:
        return 0.0
    native_features = codebook.protos[:codebook.size()].detach().float().cpu().numpy()
    native_beta = codebook.beta[:codebook.size()].detach().float().cpu().numpy()
    native_radius = codebook.radius[:codebook.size()].detach().float().cpu().numpy()
    native_kappa = codebook.kappa[:codebook.size()].detach().float().cpu().numpy()
    native_count = codebook.count[:codebook.size()].detach().cpu().numpy()
    diffs = [float(np.max(np.abs(native_features - np.stack([x.feature for x in anchors])))),
             float(np.max(np.abs(native_beta - np.asarray([x.beta for x in anchors], dtype=np.float32)))),
             float(np.max(np.abs(native_radius - np.asarray([x.radius for x in anchors], dtype=np.float32)))),
             float(np.max(np.abs(native_kappa - np.asarray([x.kappa for x in anchors], dtype=np.float32)))),
             float(np.max(np.abs(native_count - np.asarray([x.count for x in anchors]))))]
    return max(diffs)


def corrected_score(base_map: np.ndarray, top_ids: np.ndarray,
                    correction: np.ndarray, weight: float = 1.0) -> float:
    output = np.asarray(base_map, dtype=np.float32).copy()
    output[np.asarray(top_ids, dtype=np.int64)] += np.asarray(correction, dtype=np.float32) * float(weight)
    score = float(output.max())
    if not math.isfinite(score):
        raise RuntimeError("Corrected native score is nonfinite")
    return score


def mask_allowed_patch_ids(rich: RichEvidence | None) -> set[int] | None:
    if rich is None or rich.mask_status != "VALID":
        return None
    return {int(patch_id) for patch_id, coverage in rich.patch_coverage.items()
            if float(coverage) > 0.0}


def make_eval_metrics(y: Sequence[int], scores: Sequence[float],
                      thresholds: Sequence[float]) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(y, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    threshold = np.asarray(thresholds, dtype=np.float64)
    prediction = values >= threshold
    tp = int(np.sum((labels == 1) & prediction))
    tn = int(np.sum((labels == 0) & ~prediction))
    fp = int(np.sum((labels == 0) & prediction))
    fn = int(np.sum((labels == 1) & ~prediction))
    positives, negatives = tp + fn, tn + fp
    fpr = fp / negatives if negatives else None
    fnr = fn / positives if positives else None
    ber = (fpr + fnr) / 2 if fpr is not None and fnr is not None else None
    return {
        "n_object_groups": int(len(labels)),
        "positive_groups": int(positives), "negative_groups": int(negatives),
        "AUROC": float(roc_auc_score(labels, values)) if len(set(labels.tolist())) == 2 else None,
        "AP": float(average_precision_score(labels, values)) if positives else None,
        "BER": ber, "FPR": fpr, "FNR": fnr,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "prediction_rule": "group_max_score >= threshold",
    }


def load_protocol_inputs(product: str) -> tuple[dict[str, Any], dict[str, Any]]:
    role_path = RUN_ROOT / product / "role_manifest.json"
    tape_path = RUN_ROOT / product / "query_tape.json"
    role = read_json(role_path)
    tape = read_json(tape_path)
    if role.get("product") != product or tape.get("product") != product:
        raise RuntimeError(f"Frozen inputs are misbound to product {product}")
    if role.get("support_seed") != 0 or role.get("stream_seed") != 0:
        raise RuntimeError("P0 support/stream seed changed after protocol freeze")
    if tape.get("max_queries_per_group") != 1 or tape.get("query_count") != len(tape.get("queries", [])):
        raise RuntimeError("Frozen Binary query tape is malformed")
    role_hash = file_sha(role_path)
    tape_hash = file_sha(tape_path)
    index = read_json(RUN_ROOT / "input_freeze_receipt.json")
    product_row = next(row for row in index["products"] if row["product"] == product)
    if (role_hash != product_row["role_manifest_sha256"] or
            tape_hash != product_row["query_tape_sha256"]):
        raise RuntimeError("Role/tape manifest hash differs from the label-blind freeze receipt")
    return role, tape


def process_product(product: str, impl: Any, tmra: Any, v02_memory: Any,
                    backbone: Any, torch: Any, model_receipt: Mapping[str, Any],
                    global_budget: dict[str, float]) -> dict[str, Any]:
    role, tape = load_protocol_inputs(product)
    training_validation = validate_training_roles(product, role)
    category_root = RUN_ROOT / product
    category_root.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "predictions": category_root / "sealed_predictions.jsonl",
        "groups": category_root / "group_seals.jsonl",
        "disclosures": category_root / "query_disclosures.jsonl",
        "feedback": category_root / "private_feedback_receipts.jsonl",
        "updates": category_root / "branch_update_receipts.jsonl",
        "features": category_root / "feature_manifest.jsonl",
        "progress": category_root / "progress.json",
    }
    for path in output_paths.values():
        if path.name.endswith(".jsonl") and path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing real run receipt: {path}")

    cfg = native.native_p0_config()
    product_gpu_start = float(global_budget["gpu_upper"])
    setup_started = time.perf_counter()
    sync_cuda(torch)
    support_cache = native.encode_support_cache(impl, backbone, role["support"], cfg, torch)
    bank, writer, fixed_profile = native.build_native_bank(
        impl, v02_memory, role["support"], support_cache, cfg, torch)
    c1_codebooks = {}
    c1_cfgs = {}
    for branch in BRANCHES:
        c1_codebooks[branch], c1_cfgs[branch] = native.make_native_codebook(impl, bank, torch)
    memories = {
        "B0": CorrectionMemory(capacity=1024, enforce_address=False),
        "B1": CorrectionMemory(capacity=1024, enforce_address=False),
        "B2": CorrectionMemory(capacity=1024, enforce_address=True),
    }
    adapters = {branch: EvidenceAdmissionAdapter(branch=branch, memory=memories[branch])
                for branch in BRANCHES}
    broker = SealedLabelBroker(product, role, tape)
    query_by_event = {str(row["event_id"]): row for row in tape["queries"]}
    c64_cache = []
    sync_cuda(torch)
    gpu_upper = time.perf_counter() - setup_started
    global_budget["gpu_upper"] += gpu_upper
    gpu_upper = 0.0
    if global_budget["gpu_upper"] >= GPU_CEILING_SECONDS:
        raise RuntimeError("8-hour task GPU budget reached during Support setup; stopping before test stream")
    product_gpu_start = float(global_budget["gpu_upper"] - (time.perf_counter() - setup_started))
    def account_gpu(dt: float) -> None:
        nonlocal gpu_upper
        gpu_upper += float(dt)
        global_budget["gpu_upper"] += float(dt)

    encoder_wall = 0.0
    c0_wall = 0.0
    c1_wall = 0.0
    update_wall = 0.0
    feedback_io_wall = 0.0
    recalibration_count = 0
    native_shadow_max_error = {branch: 0.0 for branch in BRANCHES}
    native_shadow_score_error = {branch: 0.0 for branch in BRANCHES}
    native_parity_first20 = {"views": 0, "max_abs_score_error": 0.0,
                             "max_abs_patch_delta_error": 0.0, "status": "PENDING"}
    rich_stats = {branch: adapters[branch].stats for branch in BRANCHES}
    mask_defect_query_count = 0
    type_binding_event_count = 0
    address_refusal_first_group = None

    # C64 feature cache: role identities are fixed and verified normal before any GPU work.
    for item in role["c64"]:
        encoded, dt = timed(torch, native.encode_path, impl, backbone, str(item["image_path"]), torch)
        encoder_wall += dt
        account_gpu(dt)
        c64_cache.append({"identity": item, "features": encoded["features"],
                          "feature_sha256": encoded["feature_sha256"],
                          "image_sha256": encoded["image_sha256"]})
        append_jsonl(output_paths["features"], {
            "role": "C64", "event_id": item["event_id"], "group_id": item["group_id"],
            "image_sha256": encoded["image_sha256"], "feature_sha256": encoded["feature_sha256"],
            "feature_shape": [784, 4096], "feature_dtype": "float32", "shared_across_branches": True})

    initial_c64_scores = []
    for item in c64_cache:
        c0, dt = timed(torch, native.score_c0, impl, bank, item["features"], cfg, torch)
        c0_wall += dt
        account_gpu(dt)
        initial_c64_scores.append(float(c0["score"]))
    theta0 = float(np.quantile(np.asarray(initial_c64_scores, dtype=np.float64), .90, method="higher"))
    sigma0 = max(float(np.std(np.asarray(initial_c64_scores, dtype=np.float64), ddof=1)), .02)
    thresholds = {branch: theta0 for branch in BRANCHES}
    fixed_digest = fixed_profile["sha256"]
    normal_initial_sha = native.normal_state_digest(bank, tmra)
    initial_codebook_digests = {branch: numeric_native_digest(c1_codebooks[branch])
                                for branch in BRANCHES}

    def correction_delta(branch: str, c0: Mapping[str, Any], group_id: str,
                         position: int) -> tuple[np.ndarray, dict[str, Any], float]:
        nonlocal c1_wall
        custom = memories[branch].score(
            c0["top_features"], source_group=group_id, position=int(position))
        if branch in {"B0", "B1"}:
            delta, dt = timed(torch, native.native_c1_delta, c1_codebooks[branch],
                              c0["top_features"], torch, bank.device)
            c1_wall += dt
            account_gpu(dt)
            diff = float(np.max(np.abs(delta - custom["delta"])))
            native_shadow_score_error[branch] = max(native_shadow_score_error[branch], diff)
            return delta, custom, diff
        delta = np.asarray(custom["delta"], dtype=np.float32)
        # Until the first address refusal, B2 must match its native no-gate shadow.
        if memories["B2"].counters["address_merge_refused"] == 0:
            shadow, dt = timed(torch, native.native_c1_delta, c1_codebooks["B2"],
                               c0["top_features"], torch, bank.device)
            c1_wall += dt
            account_gpu(dt)
            diff = float(np.max(np.abs(delta - shadow)))
            native_shadow_score_error["B2"] = max(native_shadow_score_error["B2"], diff)
        else:
            diff = 0.0
        return delta, custom, diff

    def recalibrate(current_position: int, reason: str) -> dict[str, Any]:
        nonlocal recalibration_count, c0_wall, c1_wall
        scores = {branch: [] for branch in BRANCHES}
        for c64_item in c64_cache:
            c0, dt = timed(torch, native.score_c0, impl, bank, c64_item["features"], cfg, torch)
            c0_wall += dt
            account_gpu(dt)
            for branch in BRANCHES:
                delta, _, _ = correction_delta(branch, c0, c64_item["identity"]["group_id"],
                                               current_position + 1)
                scores[branch].append(corrected_score(
                    c0["base_map"], c0["top_ids"], delta, 1.0))
        result = {"reason": reason, "position": int(current_position), "c64_count": len(c64_cache),
                  "thresholds": {}, "targets": {}}
        for branch in BRANCHES:
            if len(scores[branch]) < 16:
                continue
            target = float(np.quantile(np.asarray(scores[branch], dtype=np.float64), .90,
                                       method="higher"))
            current = float(thresholds[branch])
            updated = float(np.clip(target, current - 0.01, current + 0.01))
            thresholds[branch] = updated
            result["targets"][branch] = target
            result["thresholds"][branch] = updated
        recalibration_count += 1
        return result

    manifest = {
        "schema": "abmg.m1w1.real_run.v1", "task": "LP-M1-W1-R1",
        "protocol": "protocol_adapted_P0",
        "product": product, "status": "RUNNING",
        "source_commit": native.COMMIT, "source_vendor": native.verify_pinned_vendor(),
        "model": dict(model_receipt), "training_role_validation": training_validation,
        "support_count": len(role["support"]), "c64_count": len(role["c64"]),
        "test_views": sum(len(group["views"]) for group in role["stream_group_order"]),
        "test_groups": len(role["stream_group_order"]),
        "query_count": len(query_by_event), "query_tape_sha256": file_sha(RUN_ROOT / product / "query_tape.json"),
        "role_manifest_sha256": file_sha(RUN_ROOT / product / "role_manifest.json"),
        "prior_disclosed_query_event_replays": list(
            (read_json(RUN_ROOT / "prior_attempt_budget.json").get("replayed_query_event_ids") or [])),
        "fixed_support_bank": fixed_profile, "normal_initial_sha256": normal_initial_sha,
        "normal_memory_profile": {"name": "greedy_coreset", "capacity": 1024,
                                  "ltm_capacity": 0, "buffer_capacity": 0,
                                  "minimum_events": 2, "promote_every": 16,
                                  "byte_ceiling": 2 * 1024**3},
        "initial_threshold_theta0": theta0, "initial_writer_sigma0": sigma0,
        "c1_capacity": 1024, "branches": list(BRANCHES),
        "shared_feature_stream": True, "labels_read_before_stream_seal": False,
        "mask_type_read_only_on_queried_defects": True,
    }
    write_json(category_root / "run_manifest.json", manifest)
    write_json(category_root / "initial_state.json", {
        "fixed_support_bank_sha256": fixed_digest,
        "normal_state_sha256": normal_initial_sha,
        "initial_c64_scores": initial_c64_scores,
        "theta0": theta0, "sigma0": sigma0,
        "b3_initial_thresholds": thresholds,
        "native_c1_empty_state_sha256": initial_codebook_digests,
    })

    for group_index, group in enumerate(role["stream_group_order"]):
        group_id = str(group["group_id"])
        views = group["views"]
        if len(views) != 5 or [int(row["camera_id"]) for row in views] != [1, 2, 3, 4, 5]:
            raise RuntimeError("Frozen stream is not the registered five-view group path")
        group_context: dict[str, dict[str, Any]] = {}
        group_predictions: list[dict[str, Any]] = []
        group_rows_by_branch = {branch: [] for branch in BRANCHES}
        for item in views:
            event_id = str(item["event_id"])
            position = group_index * 5 + int(item["camera_id"]) - 1
            encoded, dt = timed(torch, native.encode_path, impl, backbone,
                                str(item["image_path"]), torch)
            encoder_wall += dt
            account_gpu(dt)
            append_jsonl(output_paths["features"], {
                "role": "TEST", "event_id": event_id, "group_id": group_id,
                "camera_id": int(item["camera_id"]), "image_sha256": encoded["image_sha256"],
                "feature_sha256": encoded["feature_sha256"],
                "feature_shape": [784, 4096], "feature_dtype": "float32",
                "shared_across_branches": True})
            c0, dt = timed(torch, native.score_c0, impl, bank, encoded["features"], cfg, torch)
            c0_wall += dt
            account_gpu(dt)
            group_context[event_id] = {"identity": item, "encoded": encoded,
                                       "c0": c0, "position": position}
            for branch in BRANCHES:
                delta, diag, parity_error = correction_delta(branch, c0, group_id, position)
                score = corrected_score(c0["base_map"], c0["top_ids"], delta, 1.0)
                row = {
                    "product": product, "branch": branch, "event_id": event_id,
                    "group_id": group_id, "position": position,
                    "camera_id": int(item["camera_id"]),
                    "c0_score": float(c0["score"]), "score": score,
                    "threshold": float(thresholds[branch]),
                    "prediction": int(score >= thresholds[branch]),
                    "c1_anchor_count": (len(memories[branch].anchors) if branch == "B2"
                                        else c1_codebooks[branch].size()),
                    "top32_patch_ids_sha256": sha256_bytes(np.asarray(c0["top_ids"], dtype=np.int64).tobytes()),
                    "feature_sha256": encoded["feature_sha256"],
                    "positive_patch_contribution_mean": float(np.mean(diag["positive"])),
                    "negative_patch_contribution_mean": float(np.mean(diag["negative"])),
                    "simultaneous_meaningful_patch_count": int(np.sum(diag["simultaneous_meaningful"])),
                    "counteraction_mean": float(np.mean(diag["counteraction"])),
                    "native_shadow_score_error": float(parity_error),
                }
                group_rows_by_branch[branch].append(row)
                group_predictions.append(row)
                if group_index < 20 and branch == "B0":
                    native_parity_first20["views"] += 1
                    custom_score = corrected_score(
                        c0["base_map"], c0["top_ids"], np.asarray(diag["delta"], dtype=np.float32), 1.0)
                    native_parity_first20["max_abs_score_error"] = max(
                        native_parity_first20["max_abs_score_error"], abs(score - custom_score))
                    native_parity_first20["max_abs_patch_delta_error"] = max(
                        native_parity_first20["max_abs_patch_delta_error"], float(parity_error))

        score_seals = {branch: canonical_sha256(group_rows_by_branch[branch])
                       for branch in BRANCHES}
        group_seal = {
            "product": product, "group_id": group_id, "group_index": group_index,
            "view_count": 5, "camera_order": [1, 2, 3, 4, 5],
            "branch_prediction_sha256": score_seals,
            "group_seal_sha256": canonical_sha256({"group_id": group_id,
                                                     "group_index": group_index,
                                                     "branch_prediction_sha256": score_seals}),
            "status": "SEALED_BEFORE_FEEDBACK",
        }
        group_seal["prediction_rows_sha256"] = sha256_bytes(canonical_bytes(group_predictions))
        for row in group_predictions:
            append_jsonl(output_paths["predictions"], row)
        append_jsonl(output_paths["groups"], group_seal)

        query_event = next((str(row["event_id"]) for row in tape["queries"]
                            if str(row["group_id"]) == group_id), None)
        if query_event is not None:
            context = group_context[query_event]
            disclosure, dt = timed(torch, broker.disclose, query_event,
                                   group_seal=group_seal,
                                   image_size=tuple(context["encoded"]["image"].size),
                                   top_ids=context["c0"]["top_ids"])
            # File IO and mask decode are CPU-side; this timer is retained as a conservative sync bound.
            feedback_io_wall += dt
            disclosure_receipt = {
                "product": product, "event_id": query_event, "group_id": group_id,
                "camera_id": int(context["identity"]["camera_id"]),
                "binary_label": int(disclosure["binary_label"]),
                "group_seal_sha256": group_seal["group_seal_sha256"],
                "feedback_revealed_after_seal": True,
                "mask_type_accessed": bool(int(disclosure["binary_label"]) == 1),
                "mask_audit": disclosure.get("mask_audit"),
                "type_value": disclosure.get("type_value"),
                "type_source": disclosure.get("type_source"),
            }
            append_jsonl(output_paths["disclosures"], disclosure_receipt)
            label = int(disclosure["binary_label"])
            rich = disclosure["rich"] if label == 1 else None
            if label == 1:
                mask_defect_query_count += 1
                if rich is not None and rich.type_revealed and rich.patch_type_bindings:
                    type_binding_event_count += 1
            c0 = context["c0"]
            position = int(context["position"])
            candidate_set = candidate_templates(c0)
            outcome = outcome_name(label, float(c0["score"]), theta0)
            native_stats = {}
            branch_writes = {}
            normal_before = native.normal_state_digest(bank, tmra)
            numeric_before = {
                branch: (numeric_memory_digest(memories[branch]) if branch == "B2"
                         else numeric_native_digest(c1_codebooks[branch]))
                for branch in BRANCHES
            }
            native_shadows_before = {branch: numeric_native_digest(c1_codebooks[branch])
                                     for branch in BRANCHES}
            address_refusals_before = int(memories["B2"].counters["address_merge_refused"])

            for branch in BRANCHES:
                rich_for_branch = rich if branch in {"B1", "B2"} and label == 1 else None
                result = adapters[branch].commit_queried_event(
                    event_id=query_event, source_group=group_id, position=position,
                    label=label, c0_score=float(c0["score"]), threshold=theta0,
                    candidates=candidate_set, rich=rich_for_branch,
                    candidate_preparer=prepare_native_candidates)
                branch_writes[branch] = result
                allowed = (mask_allowed_patch_ids(rich_for_branch)
                           if branch in {"B1", "B2"} and label == 1 else None)
                prepared = prepare_native_candidates(
                    candidates=candidate_set, label=label, outcome=outcome,
                    c0_score=float(c0["score"]), threshold=theta0,
                    allowed_patch_ids=allowed)
                _, elapsed = timed(torch, native.native_c1_update,
                                   c1_codebooks[branch], prepared, label=label,
                                   outcome=outcome, position=position,
                                   torch=torch, device=bank.device)
                update_wall += elapsed
                account_gpu(elapsed)
                native_stats[branch] = native.native_c1_update.__name__

            normal_write = {"action": "verified_defect_no_normal_write"} if label == 1 else None
            if label == 0:
                normal_write, elapsed = timed(
                    torch, native.greedy_normal_update, impl, writer,
                    context["encoded"]["features"], c0, position=position,
                    theta=theta0, sigma=sigma0, torch=torch)
                update_wall += elapsed
                account_gpu(elapsed)
            normal_after = native.normal_state_digest(bank, tmra)
            normal_changed = normal_before != normal_after
            if label == 1 and normal_changed:
                raise RuntimeError("Verified Defect changed the shared Greedy normal memory")

            numeric_after = {
                branch: (numeric_memory_digest(memories[branch]) if branch == "B2"
                         else numeric_native_digest(c1_codebooks[branch]))
                for branch in BRANCHES
            }
            native_shadows_after = {branch: numeric_native_digest(c1_codebooks[branch])
                                    for branch in BRANCHES}
            for branch in BRANCHES:
                memory_error = native_memory_max_error(memories[branch], c1_codebooks[branch])
                native_shadow_max_error[branch] = max(native_shadow_max_error[branch], memory_error)
            address_refusals_after = int(memories["B2"].counters["address_merge_refused"])
            if address_refusals_before == 0 and address_refusals_after > 0 and address_refusal_first_group is None:
                address_refusal_first_group = group_index

            recalibration = None
            changed_branches = [branch for branch in BRANCHES
                                if numeric_before[branch] != numeric_after[branch] or normal_changed]
            if changed_branches:
                recalibration = recalibrate(position, "+".join(changed_branches) + ("+normal" if normal_changed else ""))
            feedback_receipt = {
                "product": product, "event_id": query_event, "group_id": group_id,
                "group_index": group_index, "camera_id": int(context["identity"]["camera_id"]),
                "binary_label": label, "c0_score": float(c0["score"]),
                "initial_c0_threshold": theta0, "outcome": outcome,
                "group_seal_sha256": group_seal["group_seal_sha256"],
                "rich_evidence": ({"mask_audit": disclosure.get("mask_audit"),
                                   "type_value": disclosure.get("type_value"),
                                   "type_source": disclosure.get("type_source")}
                                  if label == 1 else None),
                "branch_writes": branch_writes,
                "native_shadow_update": native_stats,
                "native_memory_numeric_max_error": {
                    branch: native_memory_max_error(memories[branch], c1_codebooks[branch])
                    for branch in BRANCHES},
                "native_state_sha_before": native_shadows_before,
                "native_state_sha_after": native_shadows_after,
                "normal_memory_sha_before": normal_before,
                "normal_memory_sha_after": normal_after,
                "normal_memory_changed": normal_changed,
                "normal_writer": normal_write,
                "b3_recalibration": recalibration,
            }
            append_jsonl(output_paths["feedback"], feedback_receipt)
            for branch in BRANCHES:
                append_jsonl(output_paths["updates"], {
                    "product": product, "branch": branch, "event_id": query_event,
                    "group_id": group_id, "position": position,
                    "binary_label": label,
                    "rich_fields_used": bool(branch in {"B1", "B2"} and label == 1),
                    "write_receipt": branch_writes[branch],
                    "numeric_memory_sha256": numeric_after[branch],
                    "native_shadow_sha256": native_shadows_after[branch],
                })

        if (group_index + 1) % 50 == 0 or group_index + 1 == len(role["stream_group_order"]):
            write_json(output_paths["progress"], {
                "product": product, "status": "RUNNING",
                "groups_sealed": group_index + 1,
                "views_scored": (group_index + 1) * 5,
                "queries_disclosed": len(broker.disclosed),
                "gpu_seconds_upper_bound": gpu_upper,
                "gpu_task_seconds_upper_bound": global_budget["gpu_upper"],
            })
        if global_budget["gpu_upper"] >= GPU_CEILING_SECONDS:
            raise RuntimeError("8-hour task GPU budget reached; stopping at this completed group seal")

    group_rows = read_jsonl(output_paths["groups"])
    prediction_rows = read_jsonl(output_paths["predictions"])
    if (len(group_rows) != len(role["stream_group_order"])
            or len(prediction_rows) != 5 * len(group_rows) * len(BRANCHES)):
        raise RuntimeError("Prediction stream did not complete every registered group, view, and branch")
    if broker.disclosed != query_by_event.keys():
        raise RuntimeError("Not all frozen feedback events were consumed exactly once")
    final_seal = {
        "product": product, "status": "SEALED_COMPLETE",
        "group_count": len(group_rows), "view_count": 5 * len(group_rows),
        "branch_prediction_row_count": len(prediction_rows),
        "query_count": len(broker.disclosed),
        "prediction_file_sha256": file_sha(output_paths["predictions"]),
        "group_seal_file_sha256": file_sha(output_paths["groups"]),
        "feedback_file_sha256": file_sha(output_paths["feedback"]),
        "query_disclosure_file_sha256": file_sha(output_paths["disclosures"]),
        "role_manifest_sha256": file_sha(RUN_ROOT / product / "role_manifest.json"),
        "query_tape_sha256": file_sha(RUN_ROOT / product / "query_tape.json"),
        "normal_memory_final_sha256": native.normal_state_digest(bank, tmra),
        "c1_numeric_final_sha256": {
            "B0": numeric_native_digest(c1_codebooks["B0"]),
            "B1": numeric_native_digest(c1_codebooks["B1"]),
            "B2": numeric_memory_digest(memories["B2"]),
        },
        "group_predictions_contain_no_labels": True,
        "status_detail": "all branches and groups sealed before evaluator projection",
    }
    write_json(category_root / "final_seal.json", final_seal)

    # The evaluator receives Binary labels only after the complete prediction seal.
    truth = broker.evaluate_binary_labels_after_seal(final_seal=final_seal)
    by_event = {str(row["event_id"]): row for row in prediction_rows}
    by_group: dict[str, dict[str, list[dict[str, Any]]]] = {
        branch: {} for branch in BRANCHES}
    for row in prediction_rows:
        by_group[row["branch"]].setdefault(str(row["group_id"]), []).append(row)
    evaluation = {branch: [] for branch in BRANCHES}
    group_label_disagreement_count = 0
    for group in role["stream_group_order"]:
        group_id = str(group["group_id"])
        ids = [str(view["event_id"]) for view in group["views"]]
        view_labels = {truth[event_id] for event_id in ids}
        if len(view_labels) > 1:
            group_label_disagreement_count += 1
        y_group = max(view_labels)
        for branch in BRANCHES:
            rows = by_group[branch][group_id]
            if len(rows) != 5:
                raise RuntimeError("Evaluator group projection does not have five sealed views")
            evaluation[branch].append({
                "product": product, "branch": branch, "group_id": group_id,
                "group_score": max(float(row["score"]) for row in rows),
                "group_threshold": float(rows[0]["threshold"]),
                "group_label": int(y_group),
                "view_label_disagreement": len(view_labels) > 1,
            })

    metrics = {}
    for branch in BRANCHES:
        rows = evaluation[branch]
        metrics[branch] = make_eval_metrics(
            [row["group_label"] for row in rows],
            [row["group_score"] for row in rows],
            [row["group_threshold"] for row in rows])
    base_by_group = {row["group_id"]: row for row in evaluation["B0"]}
    repair_harm = {}
    for branch in ("B1", "B2"):
        fixed = caused = 0
        for row in evaluation[branch]:
            base = base_by_group[row["group_id"]]
            base_correct = int(base["group_score"] >= base["group_threshold"]) == base["group_label"]
            branch_correct = int(row["group_score"] >= row["group_threshold"]) == row["group_label"]
            fixed += int(not base_correct and branch_correct)
            caused += int(base_correct and not branch_correct)
        repair_harm[branch] = {"repairs_vs_B0": fixed, "harms_vs_B0": caused}

    result = {
        "product": product, "protocol": "protocol_adapted_P0",
        "evaluation_unit": "registered five-view object group",
        "view_label_disagreement_groups": group_label_disagreement_count,
        "metrics": metrics, "repair_harm_vs_B0": repair_harm,
        "feedback_events": len(broker.disclosed),
        "queried_defect_events": mask_defect_query_count,
        "type_bound_defect_events": type_binding_event_count,
        "rich_feedback_stats": {branch: adapters[branch].stats for branch in BRANCHES},
        "anchor_counts": {branch: (len(memories[branch].anchors) if branch == "B2"
                                    else c1_codebooks[branch].size()) for branch in BRANCHES},
        "b2_address_merge_refusals": memories["B2"].counters["address_merge_refused"],
        "b2_first_address_refusal_group_index": address_refusal_first_group,
        "normal_memory_final": writer.audit(),
        "native_shadow_max_numeric_state_error": native_shadow_max_error,
        "native_shadow_max_score_error": native_shadow_score_error,
        "first20_group_native_parity": {
            **native_parity_first20,
            "groups": min(20, len(role["stream_group_order"])),
            "views_expected": 5 * min(20, len(role["stream_group_order"])),
            "status": "PASS" if native_parity_first20["views"] == 5 * min(20, len(role["stream_group_order"]))
            and native_parity_first20["max_abs_score_error"] <= 1e-4
            and native_parity_first20["max_abs_patch_delta_error"] <= 1e-4 else "FAIL",
        },
        "thresholds_final": thresholds,
        "b3_recalibration_count": recalibration_count,
        "timing_seconds": {"encoder_wall": encoder_wall, "c0_synchronized_wall": c0_wall,
                           "c1_synchronized_wall": c1_wall, "update_wall": update_wall,
                           "feedback_io_wall": feedback_io_wall,
                           "support_bank_setup_synchronized_wall": float(global_budget["gpu_upper"] - product_gpu_start - encoder_wall - c0_wall - c1_wall - update_wall),
                           "gpu_upper_bound": float(global_budget["gpu_upper"] - product_gpu_start)},
        "final_seal_sha256": file_sha(category_root / "final_seal.json"),
    }
    write_json(category_root / "evaluation.json", result)
    with (category_root / "per_group_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["product", "branch", "group_id", "group_label", "group_score",
                  "group_threshold", "view_label_disagreement"]
        writer_csv = csv.DictWriter(stream, fieldnames=fields)
        writer_csv.writeheader()
        for branch in BRANCHES:
            writer_csv.writerows(evaluation[branch])

    product_gpu_seconds = float(global_budget["gpu_upper"] - product_gpu_start)
    manifest.update({"status": "SEALED_COMPLETE", "final_seal_sha256": file_sha(category_root / "final_seal.json"),
                     "evaluation_sha256": file_sha(category_root / "evaluation.json"),
                     "feedback_count": len(broker.disclosed),
                     "gpu_upper_bound_seconds": product_gpu_seconds})
    write_json(category_root / "run_manifest.json", manifest)
    write_json(output_paths["progress"], {
        "product": product, "status": "SEALED_COMPLETE",
        "groups_sealed": len(group_rows), "views_scored": len(prediction_rows),
        "queries_disclosed": len(broker.disclosed),
        "gpu_seconds_upper_bound": product_gpu_seconds,
    })
    print(json.dumps({"product": product, "metrics": metrics,
                      "feedback_events": len(broker.disclosed),
                      "gpu_upper_bound_seconds": product_gpu_seconds}, indent=2))
    return result


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    expected_python = Path(r"D:\anaconda3\envs\torch\python.exe").resolve()
    if Path(os.sys.executable).resolve() != expected_python:
        raise RuntimeError(f"Real-IAD DINOv2 run must use torch env: {os.sys.executable}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Real-IAD P0 requires the authorized single CUDA device")
    pin_receipt = native.verify_pinned_vendor()
    model_receipt = native.verify_model_artifacts()
    model_started = time.perf_counter()
    sync_cuda(torch)
    impl, tmra, v02_memory, backbone = native.load_legacy_modules(torch)
    sync_cuda(torch)
    model_runtime_wall = time.perf_counter() - model_started
    model_receipt.update({"python": os.sys.executable, "torch": torch.__version__,
                          "cuda": torch.version.cuda,
                          "gpu": torch.cuda.get_device_name(0),
                          "loaded_model_layers": list(backbone.layers),
                          "loaded_model_dtype": str(next(backbone.model.parameters()).dtype),
                          "model_load_synchronized_wall_seconds": model_runtime_wall})
    write_json(RUN_ROOT / "vendor_manifest.json", pin_receipt)
    write_json(RUN_ROOT / "model_runtime_receipt.json", model_receipt)
    continuation_budget_path = RUN_ROOT / "continuation_budget.json"
    prior_budget_path = (continuation_budget_path if continuation_budget_path.is_file()
                         else RUN_ROOT / "prior_attempt_budget.json")
    prior_budget = read_json(prior_budget_path)
    prior_gpu_upper = float(prior_budget["cumulative_gpu_upper_bound_seconds"])
    if not math.isfinite(prior_gpu_upper) or prior_gpu_upper < 0 or prior_gpu_upper >= GPU_CEILING_SECONDS:
        raise RuntimeError("Prior-attempt GPU upper bound is invalid or already exhausts the 8-hour cap")
    run_root_manifest = {
        "schema": "abmg.m1w1.real_campaign.v1", "task": "LP-M1-W1-R1",
        "protocol": "protocol_adapted_P0", "status": "RUNNING",
        "products": list(PRODUCTS), "model": model_receipt,
        "source_commit": native.COMMIT,
        "gpu_budget_ceiling_seconds": GPU_CEILING_SECONDS,
        "gpu_budget_balance_before_run": "prior R1 attempts accounted; unrelated GPU work not measured",
        "prior_attempt_gpu_upper_bound_seconds": prior_gpu_upper,
        "prior_attempt_budget_sha256": file_sha(prior_budget_path),
        "prior_disclosed_query_event_replays": list(prior_budget.get("replayed_query_event_ids") or []),
        "started_local": time.strftime("%Y-%m-%d %H:%M:%S Australia/Sydney"),
        "category_results": [],
    }
    write_json(RUN_ROOT / "campaign_manifest.json", run_root_manifest)
    budget = {"gpu_upper": prior_gpu_upper + model_runtime_wall}
    results = []
    try:
        for product in PRODUCTS:
            category_root = RUN_ROOT / product
            evaluation_path = category_root / "evaluation.json"
            category_manifest_path = category_root / "run_manifest.json"
            if (evaluation_path.is_file() and (category_root / "final_seal.json").is_file()
                    and category_manifest_path.is_file()
                    and read_json(category_manifest_path).get("status") == "SEALED_COMPLETE"):
                result = read_json(evaluation_path)
                if result.get("product") != product:
                    raise RuntimeError(f"Completed evaluation is misbound to {product}")
            else:
                result = process_product(product, impl, tmra, v02_memory,
                                         backbone, torch, model_receipt, budget)
            results.append(result)
            run_root_manifest["category_results"] = [
                {"product": row["product"], "evaluation": row["metrics"]} for row in results]
            run_root_manifest["gpu_upper_bound_seconds"] = budget["gpu_upper"]
            write_json(RUN_ROOT / "campaign_manifest.json", run_root_manifest)
        run_root_manifest["status"] = "SEALED_COMPLETE"
        run_root_manifest["gpu_upper_bound_seconds"] = budget["gpu_upper"]
        run_root_manifest["gpu_upper_bound_hours"] = budget["gpu_upper"] / 3600.0
        write_json(RUN_ROOT / "campaign_manifest.json", run_root_manifest)
        write_json(RUN_ROOT / "campaign_evaluation.json", {
            "protocol": "protocol_adapted_P0", "products": results,
            "macro_mean_by_branch": {
                branch: {metric: float(np.mean([row["metrics"][branch][metric]
                                                for row in results if row["metrics"][branch][metric] is not None]))
                         if any(row["metrics"][branch][metric] is not None for row in results) else None
                         for metric in ("AUROC", "AP", "BER", "FPR", "FNR")}
                for branch in BRANCHES
            },
            "gpu_upper_bound_seconds": budget["gpu_upper"],
            "gpu_upper_bound_hours": budget["gpu_upper"] / 3600.0,
            "status": "COMPLETE",
        })
    except Exception as exc:
        run_root_manifest["status"] = "FAILED_OR_BUDGET_STOP"
        run_root_manifest["failure"] = {"type": type(exc).__name__, "message": str(exc),
                                         "gpu_upper_bound_seconds": budget["gpu_upper"]}
        write_json(RUN_ROOT / "campaign_manifest.json", run_root_manifest)
        raise


if __name__ == "__main__":
    main()
