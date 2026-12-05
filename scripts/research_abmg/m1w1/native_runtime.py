"""Minimal pinned native Real-IAD runtime for LP-M1-W1-R1.

The encoder, PatchVMB and Greedy MemoryArm are imported from exact Git objects
at the November baseline commit. P0 bank construction and score extraction
below are narrow copies of the corresponding pinned functions; this module
does not import the previous repository worktree or launch its old CLI.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np


REPO = Path(r"E:\Memory-Governed-Online-Few-Shot-Anomaly-Detection")
COMMIT = "45f9ba81437003b519d1f217ba3268a5d2f13201"
VENDOR = Path(__file__).resolve().parent / "vendor" / "previous_paper_45f9ba8"
CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
HUB_SOURCE = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
EXPECTED_CHECKPOINT_SHA = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
EXPECTED_HUB_TREE_SHA = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"
FEATURE_SHAPE = (784, 4096)
CORRECTION_CAPACITY = 1024


PINNED_FILES = {
    "test_phase3_AIF_simplified_v22.py": {
        "blob": "ad7fc242a4752d8d4057bc9eed50d60708939513",
        "sha256": "bfc871d5a9a32b2f5bdb9d7aab5177e702dec2e1110a6632f20bd13c20fcba30",
        "use": "PatchVMB, SignedCorrectionCodebook, support augmentation, DINO wrapper, C0 write eligibility",
    },
    "vmb_visionad_new.py": {
        "blob": "2987372b43b54eb6d81590d80fdd33471633a86e",
        "sha256": "bd6545bf5ff63acce01792e5d42aa964c88e73fb59670febeb55f2d1139a409a",
        "use": "DINOv2 ViT-L/14 Reg4 blocks and 448/392 preprocessing",
    },
    "experiments/v02_memory.py": {
        "blob": "9123ae0512206e169684a3f697ab878995fbae12",
        "sha256": "3c4e247e3a41dc9acc8147a35aa892cf3f3571aca85beb4169809bd70ad48ae0",
        "use": "Greedy normal MemoryArm writer",
    },
    "experiments/tmra_compact_memory.py": {
        "blob": "051946639875b78d35f463bb21773d3685289f94",
        "sha256": "2a76351e68aacf443e29e428255eba2e46eec3547351bcb721725662d0469644",
        "use": "Native mutable normal codebook access for Greedy MemoryArm",
    },
    "experiments/tmra_recurrence_core.py": {
        "blob": "6a78cdeb0eedc74708b8f815f71cf71cb536e80a",
        "sha256": "3c61029cad93d24c4dcf470d26bb90fe1e1f174beb5ea25ad4fe42a9db370be2",
        "use": "Exact dependency imported by the pinned TMRA-II memory helper",
    },
    "experiments/a0_a1_memory_methods.py": {
        "blob": "b824a7efe64117b306e7e58a289863f3433149dd",
        "sha256": "64bcf052a17335c82f2723ea4dc1e565e16e76f2fccec51c1934775bbdec8c15",
        "use": "Exact dependency imported by the pinned TMRA-II memory helper",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_tree(root: Path) -> tuple[str, int, int]:
    entries = sorted(path for path in root.rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts
                     and ".git" not in path.parts and path.suffix != ".pyc")
    digest = hashlib.sha256()
    total = 0
    for path in entries:
        file_sha = sha256_file(path)
        total += path.stat().st_size
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative + b"\0" + file_sha.encode("ascii") + b"\n")
    return digest.hexdigest(), len(entries), total


def verify_pinned_vendor() -> dict[str, Any]:
    rows = []
    for relative, expected in PINNED_FILES.items():
        path = VENDOR / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned source snapshot: {relative}")
        actual = sha256_file(path)
        if actual != expected["sha256"]:
            raise RuntimeError(f"Pinned source snapshot hash mismatch: {relative}")
        rows.append({"path": relative, "git_blob": expected["blob"],
                     "sha256": actual, "use": expected["use"]})
    return {"commit": COMMIT, "files": rows, "status": "PINNED_SNAPSHOT_VERIFIED"}


def verify_model_artifacts() -> dict[str, Any]:
    if not CHECKPOINT.is_file() or not HUB_SOURCE.is_dir():
        raise FileNotFoundError("Authorized local DINOv2 checkpoint/source tree is unavailable")
    checkpoint_sha = sha256_file(CHECKPOINT)
    tree_sha, tree_count, tree_bytes = sha256_tree(HUB_SOURCE)
    if checkpoint_sha.lower() != EXPECTED_CHECKPOINT_SHA or tree_sha != EXPECTED_HUB_TREE_SHA:
        raise RuntimeError("Local DINOv2 checkpoint or Hub source identity differs from its registered hash")
    return {"checkpoint_path": str(CHECKPOINT), "checkpoint_sha256": checkpoint_sha,
            "hub_source_path": str(HUB_SOURCE), "hub_source_tree_sha256": tree_sha,
            "hub_source_file_count": tree_count, "hub_source_bytes": tree_bytes,
            "status": "MODEL_ARTIFACTS_VERIFIED"}


def load_legacy_modules(torch: Any):
    verify_pinned_vendor()
    vendor = str(VENDOR)
    experiments = str(VENDOR / "experiments")
    for entry in (vendor, experiments):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import test_phase3_AIF_simplified_v22 as impl
    import tmra_compact_memory as tmra
    import v02_memory
    if Path(impl.__file__).resolve() != VENDOR / "test_phase3_AIF_simplified_v22.py":
        raise RuntimeError("Legacy native implementation resolved outside the pinned snapshot")
    if Path(v02_memory.__file__).resolve() != VENDOR / "experiments" / "v02_memory.py":
        raise RuntimeError("Greedy MemoryArm resolved outside the pinned snapshot")

    original_hub_load = torch.hub.load
    original_download = torch.hub.download_url_to_file

    def offline_load(repo_or_dir, model, *args, **kwargs):
        if str(repo_or_dir) != "facebookresearch/dinov2":
            raise RuntimeError(f"Unexpected Torch Hub repository request: {repo_or_dir}")
        kwargs["source"] = "local"
        kwargs["pretrained"] = True
        return original_hub_load(str(HUB_SOURCE), model, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise RuntimeError("Network fetch is disabled for the authorized local DINOv2 runtime")

    torch.hub.set_dir(str(Path.home() / ".cache/torch/hub"))
    torch.hub.load = offline_load
    torch.hub.download_url_to_file = no_network
    try:
        impl.set_seed(0)
        backbone = impl.DINOv2MultiLayerBackbone(device="cuda")
    finally:
        torch.hub.load = original_hub_load
        torch.hub.download_url_to_file = original_download
    if len(backbone.layers) != 4 or tuple(backbone.layers) != (5, 11, 17, 23):
        raise RuntimeError(f"Unexpected DINOv2 Reg4 layer set: {backbone.layers}")
    return impl, tmra, v02_memory, backbone


def native_p0_config() -> Any:
    # Exact values from the pinned r3_fullstream_2x2._native_config / P0 profile.
    return SimpleNamespace(
        device="cuda", augmentation_seed=0, bank_seed=0,
        fixed_capacity=25000, fixed_per_image=5000, augmentations=4,
        include_identity=False, multiplier=2.5, feature_fuse="concat",
        topk_patches=32, image_aggregation="max", image_topk=64,
        image_quantile=0.95, knn=5,
    )


def deterministic_subseed(seed: int, *identity: object) -> int:
    key = "|".join([str(seed), *(str(value) for value in identity)])
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def encode_path(impl: Any, backbone: Any, path: str, torch: Any) -> dict[str, Any]:
    started = time.perf_counter()
    image = impl.load_rgb(path)
    features, global_feature = impl.encode_pil(backbone, image, "concat")
    if len(features) != 1 or tuple(features[0].shape) != FEATURE_SHAPE:
        raise RuntimeError(f"Native Reg4 feature contract failed for {path}: {[tuple(x.shape) for x in features]}")
    feature = features[0].detach().float().cpu().contiguous()
    if not bool(torch.isfinite(feature).all()):
        raise RuntimeError(f"Nonfinite native DINOv2 features for {path}")
    torch.cuda.synchronize()
    return {"image": image, "features": [feature],
            "global_cls": global_feature.detach().float().cpu().contiguous(),
            "image_sha256": sha256_file(Path(path)),
            "encoding_seconds": time.perf_counter() - started,
            "feature_sha256": hashlib.sha256(feature.numpy().tobytes()).hexdigest()}


def encode_support_cache(impl: Any, backbone: Any,
                         support_items: Sequence[Mapping[str, Any]], cfg: Any,
                         torch: Any) -> dict[str, list[list[Any]]]:
    cache: dict[str, list[list[Any]]] = {}
    augmentation = impl.SupportAugConfig()
    for item in support_items:
        path = str(item["image_path"])
        image = impl.load_rgb(path)
        image_seed = deterministic_subseed(cfg.augmentation_seed, path)
        random.seed(image_seed)
        np.random.seed(image_seed % (2**32 - 1))
        torch.manual_seed(image_seed)
        torch.cuda.manual_seed_all(image_seed)
        refs = impl.make_support_refs(
            image, backbone, augmentation, cfg.augmentations,
            baseline_compat=False, include_identity=cfg.include_identity)
        entries = []
        for ref in refs:
            features, _ = impl.encode_pil(backbone, ref, cfg.feature_fuse)
            entries.append([impl.l2_normalize(value).detach().to("cpu", dtype=torch.float16)
                            for value in features])
        if len(entries) != cfg.augmentations:
            raise RuntimeError(f"Support augmentation count differs from P0: {path}")
        cache[path] = entries
    return cache


def build_native_bank(impl: Any, v02_memory: Any, support_items: Sequence[Mapping[str, Any]],
                      support_cache: Mapping[str, Any], cfg: Any, torch: Any):
    if len(support_items) != 4 or len(support_cache) != 4:
        raise ValueError("Native P0 bank requires exactly four Support normals")
    chosen = [str(item["image_path"]) for item in support_items]
    bank = impl.PatchVMB(
        device=cfg.device, K_normal_fixed=cfg.fixed_capacity,
        K_normal_dyn=1024, K_normal_ltm=512, K_defect=256, K_concept=4096,
        knn_k_normal=cfg.knn,
        corr_cfg=impl.CorrectionConfig(enabled=False), use_defect_bank=False)
    bank.bank_dtype = torch.float16
    init_feat = support_cache[chosen[0]][0]
    bank._init_concepts_if_needed("p0", [value.to(cfg.device) for value in init_feat])
    bank.concept_cb["p0"][0].update(
        init_feat[0][:min(256, len(init_feat[0]))].to(cfg.device))
    references = []
    for path in chosen:
        for view_index, feature_set in enumerate(support_cache[path]):
            sampled_layers = []
            for layer_index, features in enumerate(feature_set):
                take = min(cfg.fixed_per_image, int(features.shape[0]))
                rng = np.random.RandomState(deterministic_subseed(
                    cfg.bank_seed, path, view_index, layer_index))
                indices = rng.choice(int(features.shape[0]), size=take, replace=False)
                sampled_layers.append(features[indices].to(cfg.device))
            references.append(sampled_layers)
    impl.set_seed(0)
    bank.build_fixed_normal_from_support(
        cls_name="p0", support_feats=references, mode=0, view="id",
        normal_seed_patches=8192, seed=cfg.bank_seed)
    bank.use_defect_bank = False
    bank.corr_cfg.enabled = False
    profile = fixed_bank_profile(bank)
    if (profile["total_prototypes"] != 8192 or
            profile["total_feature_bytes"] != 64 * 1024 * 1024 or
            profile["layers"][0]["feature_dim"] != 4096 or
            profile["layers"][0]["dtype"] != "float16"):
        raise RuntimeError(f"Native Support bank violates the frozen 8192x4096 FP16 contract: {profile}")
    settings = SimpleNamespace(flat=1024, stm=1024, ltm=0, buffer=0,
                               min_events=2, promote_every=16, cap_bytes=2 * 1024**3)
    writer = v02_memory.MemoryArm("greedy_coreset", bank, settings, seed=0)
    if bank.corr_cfg.enabled or bank.use_defect_bank:
        raise RuntimeError("Native C0 bank must keep C1 and defect-bank scoring disabled")
    return bank, writer, profile


def fixed_bank_profile(bank: Any) -> dict[str, Any]:
    layers = bank.normal_fixed["p0"][0]["id"]
    digest = hashlib.sha256()
    info = []
    for index, codebook in enumerate(layers):
        prototypes = codebook.protos.detach().to("cpu").contiguous().numpy()
        digest.update(prototypes.tobytes())
        info.append({"layer": index, "n_prototypes": int(prototypes.shape[0]),
                     "feature_dim": int(prototypes.shape[1]),
                     "capacity": int(codebook.K), "dtype": str(prototypes.dtype),
                     "bytes": int(prototypes.nbytes)})
    return {"layers": info, "sha256": digest.hexdigest(),
            "total_prototypes": sum(item["n_prototypes"] for item in info),
            "total_feature_bytes": sum(item["bytes"] for item in info)}


def make_native_codebook(impl: Any, bank: Any, torch: Any):
    cfg = copy.deepcopy(bank.corr_cfg)
    expected = {
        "corr_weight": 1.0, "beta_scale": 0.5, "beta_min": 0.02, "beta_max": 0.20,
        "outcome_weight_fp": 1.30, "outcome_weight_fn": 1.20,
        "outcome_weight_tn": 0.60, "outcome_weight_tp": 0.80,
        "patch_beta_floor": 0.75, "patch_beta_cap": 1.25,
        "patch_beta_power": 1.0, "radius0": 0.10, "radius_min": 0.05,
        "radius_max": 0.25, "kappa0": 1.0, "kappa_inc": 0.10,
        "kappa_max": 5.0, "merge_eps": 0.05,
        "min_dN_for_store_fp": 0.10, "min_dN_for_store_fn": 0.12,
        "enable_sign_aware_write": True, "enable_patch_weighted_beta": True,
        "enable_sign_aware_retention": True, "keep_defect_bank": False,
    }
    mismatches = {name: (getattr(cfg, name, None), value)
                  for name, value in expected.items()
                  if getattr(cfg, name, None) != value}
    if mismatches:
        raise RuntimeError(f"Native P0 C1 profile differs from its frozen November recipe: {mismatches}")
    cfg.K_correction = CORRECTION_CAPACITY
    cfg.enabled = True
    return impl.SignedCorrectionCodebook(
        CORRECTION_CAPACITY, FEATURE_SHAPE[1], bank.device, cfg), cfg


def score_c0(impl: Any, bank: Any, feature_layers: Sequence[Any], cfg: Any,
             torch: Any) -> dict[str, Any]:
    if bank.corr_cfg.enabled or bank.use_defect_bank:
        raise RuntimeError("Native base scorer must be evaluated with C1/defect bank disabled")
    s_maps, summary = bank.score_single_view(
        cls_name="p0", feats_per_layer=list(feature_layers), mode=0, view="id",
        topk_patches=cfg.topk_patches, mode_scoring="boost",
        lam=0.8, tau_close=0.20, gamma=1.0)
    if len(s_maps) != 1:
        raise RuntimeError("Frozen P0 concat profile requires one feature layer")
    base_map = s_maps[0].detach().float().to("cpu").contiguous().numpy().astype(np.float32, copy=True)
    ids = np.asarray(summary["layer0"]["topk_patch_idx"], dtype=np.int64)
    if base_map.shape != (784,) or ids.shape != (32,) or len(set(ids.tolist())) != 32:
        raise RuntimeError("Native C0 score map/Top-32 contract failed")
    q = impl.l2_normalize(feature_layers[0].to(bank.device))
    d_n, _ = bank._dN_min_fixed_dyn("p0", 0, "id", 0, q)
    top_features = q[torch.as_tensor(ids, device=bank.device, dtype=torch.long)]
    top_features_np = top_features.detach().float().cpu().numpy().astype(np.float32, copy=True)
    top_d_n = d_n[torch.as_tensor(ids, device=bank.device, dtype=torch.long)]
    top_d_n_np = top_d_n.detach().float().cpu().numpy().astype(np.float32, copy=True)
    score = float(base_map.max())
    if not np.isfinite(base_map).all() or not np.isfinite(top_features_np).all() or not np.isfinite(top_d_n_np).all():
        raise RuntimeError("Native C0 map/Top-32 contains nonfinite values")
    return {"base_map": base_map, "top_ids": ids,
            "top_features": top_features_np, "top_d_n": top_d_n_np,
            "score": score, "summary": summary}


def native_c1_delta(codebook: Any, top_features: np.ndarray, torch: Any,
                    device: Any) -> np.ndarray:
    q = torch.as_tensor(top_features, device=device, dtype=torch.float32)
    delta = codebook.apply(q).detach().float().cpu().numpy().astype(np.float32, copy=True)
    if delta.shape != (32,) or not np.isfinite(delta).all():
        raise RuntimeError("Native Gaussian C1 score has invalid Top-32 output")
    return delta


def native_c1_update(codebook: Any, candidates: Sequence[Any], *, label: int,
                     outcome: str, position: int, torch: Any, device: Any) -> dict[str, int]:
    selected = [candidate for candidate in candidates if candidate.native_gate_passed]
    if not selected:
        return {"inserted": 0, "merged": 0, "replaced": 0, "skipped": 0}
    features = torch.as_tensor(np.asarray([candidate.feature for candidate in selected], dtype=np.float32),
                               device=device, dtype=torch.float32)
    sign = 1.0 if int(label) == 1 else -1.0
    beta = torch.as_tensor([sign * float(candidate.beta_abs) for candidate in selected],
                           device=device, dtype=torch.float32)
    stats = codebook.update(features, beta, outcome=outcome, step=int(position))
    return {str(key): int(value) for key, value in stats.items()}


def greedy_normal_update(impl: Any, writer: Any, feature_layers: Sequence[Any],
                         c0: Mapping[str, Any], *, position: int,
                         theta: float, sigma: float, torch: Any) -> dict[str, Any]:
    allow, keep, reason, info = impl.select_informative_normal_write(
        score=float(c0["score"]), theta=float(theta), sigmaN=max(float(sigma), 0.02),
        pred_defect=bool(float(c0["score"]) >= float(theta)), novelty=0.0)
    if not allow:
        return {"action": "native_gate_no_write", "reason": str(reason), "keep": int(keep)}
    writer.update(
        impl, list(feature_layers), {0: [int(index) for index in c0["top_ids"]]},
        int(position), score=float(c0["score"]), theta=float(theta), sigma=float(sigma))
    return {"action": "native_greedy_normal_update", "reason": str(reason),
            "keep": int(keep), "write_value": float(info["write_value"]),
            "memory": writer.audit()}


def normal_state_digest(bank: Any, tmra: Any) -> str:
    digest = hashlib.sha256()
    for role, codebooks in zip(("stm", "ltm", "buffer"), tmra.codebooks(bank)):
        digest.update(role.encode("ascii") + b"\0")
        for index, codebook in enumerate(codebooks):
            prototypes = codebook.protos.detach().to("cpu").contiguous().numpy()
            digest.update(str(index).encode("ascii") + b"\0")
            digest.update(str(prototypes.shape).encode("ascii") + b"\0")
            digest.update(prototypes.tobytes())
    return digest.hexdigest()

