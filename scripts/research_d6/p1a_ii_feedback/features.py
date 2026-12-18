from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
HUB_SOURCE = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth"
EXPECTED_CHECKPOINT_SHA = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
EXPECTED_SOURCE_SHA = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"
MODEL_NAME = "dinov2_vitl14_reg"


def _load_preprocess_module():
    directory = ROOT / "scripts" / "research_d6" / "p2" / "e2a1"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    import preprocess
    return preprocess


def _load_p1a_module():
    path = ROOT / "scripts" / "research_d6" / "p1a" / "extract_features.py"
    name = "a_ii_0_local_p1a_loader"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("local frozen DINO loader source is unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_identity() -> dict[str, Any]:
    p1a = _load_p1a_module()
    checkpoint_sha = p1a.sha256_file(CHECKPOINT)
    source_sha, file_count, byte_count = p1a.tree_sha256(HUB_SOURCE)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA or source_sha != EXPECTED_SOURCE_SHA:
        raise RuntimeError("local DINOv2 source or checkpoint identity mismatch")
    return {
        "model": MODEL_NAME, "checkpoint_sha256": checkpoint_sha,
        "hub_source_tree_sha256": source_sha, "hub_source_files": file_count,
        "hub_source_bytes": byte_count,
    }


def preprocess_image(image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    preprocess = _load_preprocess_module()
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode != "RGB":
        oriented = oriented.convert("RGB")
    tensor, metadata = preprocess.image_to_canonical(oriented)
    mask = np.asarray(metadata["mask_dinov2"], dtype=bool).reshape(32, 32)
    if tuple(tensor.shape) != (1, 3, 448, 448) or tensor.dtype != np.float32:
        raise ValueError("E2-A1 canonical preprocessing contract changed")
    metadata["valid_patch_mask_grid"] = mask
    return np.asarray(tensor[0], dtype=np.float32), metadata


class FrozenDinoExtractor:
    """Offline-only E2-A1 final-layer DINOv2 patch-token extractor."""

    def __init__(self, device: str = "cuda:0"):
        import torch
        import torchvision
        if torch.__version__ != "2.0.1+cu117" or torchvision.__version__ != "0.15.2+cu117":
            raise RuntimeError(f"registered DINOv2 runtime mismatch: torch={torch.__version__}, torchvision={torchvision.__version__}")
        identity = source_identity()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in the registered torch environment")
        torch.set_num_threads(2)
        torch.cuda.set_device(device)
        p1a = _load_p1a_module()
        self.sensor = p1a.load_frozen_sensor(torch, device=torch.device(device))
        self.sensor.cleanup()
        self.model = self.sensor.backbone.model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.torch = torch
        self.device = torch.device(device)
        self.identity = {**identity, "device": str(self.device), "precision": "float32",
                         "torch": torch.__version__, "torchvision": torchvision.__version__,
                         "feature_schema": "d6.e2.shared_spatial_tokens.v1",
                         "source_layer": "official forward_features x_norm_patchtokens",
                         "patch_tokens": 1024, "dimension": core.DIM}

    def extract(self, image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
        tensor, metadata = preprocess_image(image)
        x = self.torch.from_numpy(tensor[None]).to(device=self.device, dtype=self.torch.float32)
        with self.torch.inference_mode():
            output = self.model.forward_features(x)
        if "x_norm_patchtokens" not in output:
            raise KeyError("DINOv2 forward_features omitted x_norm_patchtokens")
        raw = output["x_norm_patchtokens"][0].detach().float().cpu().numpy()
        if raw.shape != (1024, core.DIM) or not np.isfinite(raw).all():
            raise ValueError("unexpected frozen patch-token shape or values")
        norms = np.linalg.norm(raw.astype(np.float64), axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("DINOv2 returned a zero patch token")
        tokens = np.ascontiguousarray(raw / norms.astype(np.float32), dtype=np.float32)
        token_norm_error = float(np.max(np.abs(np.linalg.norm(tokens.astype(np.float64), axis=1) - 1.0)))
        if token_norm_error > 1e-5:
            raise ValueError("unit-normalized patch-token check failed")
        return tokens, {"preprocess": {k: v for k, v in metadata.items() if k != "valid_patch_mask_grid"},
                        "valid_patch_mask_grid": metadata["valid_patch_mask_grid"],
                        "patch_token_shape": list(tokens.shape), "token_norm_max_error": token_norm_error,
                        "feature_schema": self.identity["feature_schema"]}

    def close(self) -> None:
        del self.model
        self.sensor.cleanup()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def save_feature_bundle(path: Path, item_id: str, image_sha256: str, tokens: np.ndarray,
                        valid_mask: np.ndarray, feature_identity: dict[str, Any]) -> dict[str, Any]:
    tokens = np.asarray(tokens, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool).reshape(32, 32)
    if tokens.shape != (1024, core.DIM) or not np.isfinite(tokens).all() or not valid.any():
        raise ValueError("invalid synthetic feature bundle")
    payload = core.npz_bytes(tokens=tokens, valid_mask=valid)
    if path.exists():
        if core.sha256_file(path) != core.sha256_bytes(payload):
            raise FileExistsError("existing synthetic feature bundle identity mismatch")
    else:
        core.write_once(path, payload)
    return {
        "item_id": item_id, "image_sha256": image_sha256,
        "feature_relpath": path.name, "feature_sha256": core.sha256_bytes(payload),
        "feature_shape": list(tokens.shape), "feature_dtype": "float32",
        "model": feature_identity["model"], "checkpoint_sha256": feature_identity["checkpoint_sha256"],
        "hub_source_tree_sha256": feature_identity["hub_source_tree_sha256"],
        "feature_schema": feature_identity["feature_schema"], "device": feature_identity["device"],
    }


def deterministic_test_tokens(seed: int, valid_mask: np.ndarray) -> np.ndarray:
    """Numeric adapter for algebra tests only; never represents DINO features."""
    rng = np.random.default_rng(seed)
    tokens = rng.normal(size=(1024, core.DIM)).astype(np.float32)
    tokens /= np.linalg.norm(tokens, axis=1, keepdims=True)
    if not np.asarray(valid_mask, dtype=bool).any():
        raise ValueError("valid patch mask required")
    return tokens
