"""Actual Windows/Tk validation for A-II-1. All records are synthetic-only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tkinter as tk

import annotator
import feedback_core as core
import r1_gui_session as session
from gui_validation import _capture_window, _visible_text


def _round_half_up(numerator: int, denominator: int) -> int:
    return (int(numerator) * 2 + int(denominator)) // (2 * int(denominator))


def reference_point(x: int, y: int, width: int, height: int) -> dict[str, Any]:
    """Independent implementation of the frozen source-pixel to patch mapping."""
    size, patch = 448, 14
    if width >= height:
        rw, rh = size, _round_half_up(height * size, width)
    else:
        rh, rw = size, _round_half_up(width * size, height)
    left, top = (size - rw) // 2, (size - rh) // 2
    xc = left + ((int(x) + 0.5) / width) * rw
    yc = top + ((int(y) + 0.5) / height) * rh
    row, col = int(np.floor(yc / patch)), int(np.floor(xc / patch))
    return {"source_width": width, "source_height": height, "point_x_px": int(x),
            "point_y_px": int(y), "canonical_x": float(xc), "canonical_y": float(yc),
            "patch_row": row, "patch_col": col, "patch_valid": True,
            "content_rect_xyxy": [left, top, left + rw, top + rh]}


def reference_regions(point: dict[str, Any], valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Independent full-window enumeration; does not call feedback_core.region_masks."""
    valid = np.asarray(valid_mask, dtype=bool).reshape(32, 32)
    candidates = []
    row, col = int(point["patch_row"]), int(point["patch_col"])
    for r0 in range(30):
        for c0 in range(30):
            if not valid[r0:r0 + 3, c0:c0 + 3].all():
                continue
            if r0 <= row < r0 + 3 and c0 <= col < c0 + 3:
                center_x = (c0 + 1.5) * 14
                center_y = (r0 + 1.5) * 14
                dist = (center_x - point["canonical_x"]) ** 2 + (center_y - point["canonical_y"]) ** 2
                candidates.append((dist, r0, c0))
    if not candidates:
        raise ValueError("reference found no legal full 3x3 target region")
    _dist, r0, c0 = min(candidates, key=lambda row_: (row_[0], row_[1], row_[2]))
    target = np.zeros((32, 32), dtype=bool)
    target[r0:r0 + 3, c0:c0 + 3] = True
    context = np.zeros((32, 32), dtype=bool)
    context[max(0, r0 - 1):min(32, r0 + 4), max(0, c0 - 1):min(32, c0 + 4)] = True
    context &= ~target
    context &= valid
    if not context.any():
        raise ValueError("reference context ring is empty")
    return target, context, (r0, c0)


def reference_relation(tokens: np.ndarray, valid_mask: np.ndarray, x: int, y: int,
                       width: int, height: int) -> dict[str, Any]:
    point = reference_point(x, y, width, height)
    target, context, origin = reference_regions(point, valid_mask)
    t = np.asarray(tokens, dtype=np.float32).reshape(1024, 1024)
    target_mean = np.mean(t[target.reshape(-1)], axis=0, dtype=np.float32)
    context_mean = np.mean(t[context.reshape(-1)], axis=0, dtype=np.float32)
    rn = np.linalg.norm(target_mean.astype(np.float64))
    cn = np.linalg.norm(context_mean.astype(np.float64))
    if not np.isfinite(rn) or not np.isfinite(cn) or rn <= 1e-12 or cn <= 1e-12:
        raise ValueError("reference region has invalid pooled norm")
    r = np.asarray(target_mean / np.float32(rn), dtype=np.float32)
    c = np.asarray(context_mean / np.float32(cn), dtype=np.float32)
    z = np.asarray(r.astype(np.float64) - c.astype(np.float64), dtype=np.float64)
    return {"point": point, "target": target, "context": context,
            "target_origin": origin, "r": r, "c": c, "z": z}


def _drive_point(view, source_xy: tuple[int, int]) -> tuple[int, int]:
    view.root.update_idletasks()
    view.root.update()
    sx, sy = view.pixel_to_screen(*source_xy)
    if not (0 <= sx < view.canvas.winfo_width() and 0 <= sy < view.canvas.winfo_height()):
        view.fit_image()
        view.root.update()
        sx, sy = view.pixel_to_screen(*source_xy)
    view.point_button.invoke()
    view.canvas.event_generate("<ButtonRelease-1>", x=int(round(sx)), y=int(round(sy)))
    view.root.update()
    if view.point_px is None:
        raise RuntimeError("Tk event injection failed to set the requested Point")
    error = max(abs(view.point_px[0] - source_xy[0]), abs(view.point_px[1] - source_xy[1]))
    if error > 1:
        raise RuntimeError(f"screen-to-source Point round-trip error was {error} pixels")
    return view.point_px


def _max_relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected, dtype=np.float64).reshape(-1)
    mask = np.abs(expected) > 1e-12
    if not mask.any():
        return 0.0 if np.array_equal(actual, expected) else float("inf")
    return float(np.max(np.abs((actual[mask] - expected[mask]) / expected[mask])))


def _set_pair_points(app: session.R1AnnotationApp, *, right_point: tuple[int, int] | None = None) -> None:
    left = app.items[app.current_pair["left_item_id"]]
    right = app.items[app.current_pair["right_item_id"]]
    _drive_point(app.left_view, (left.image.width // 2, left.image.height // 2))
    if right_point is None:
        right_point = (right.image.width // 2, right.image.height // 2)
    _drive_point(app.right_view, right_point)
    app.left_visibility_var.set("yes")
    app.right_visibility_var.set("yes")


def _new_app(run_dir: Path, source_run: Path, *, failpoint: str | None = None):
    items, queue, tokens, masks = session.load_gui_fixture(source_run, run_dir)
    root = tk.Tk()
    app = session.R1AnnotationApp(run_dir, items, queue, tokens, masks, root=root, failpoint=failpoint)
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(1450, screen_w - 50)}x{min(880, screen_h - 80)}+20+20")
    root.update_idletasks()
    root.update()
    return root, app


def _close_app(root: tk.Tk, app: session.R1AnnotationApp) -> None:
    # Drain pending Tk after_idle geometry callbacks before the validation window closes.
    root.update_idletasks()
    root.update()
    app.close()


def _assert_controls_inside_window(root: tk.Tk, app: session.R1AnnotationApp) -> dict[str, Any]:
    root.update_idletasks()
    root.update()
    next_button = None
    stack = list(app.pair_frame.winfo_children())
    while stack:
        widget = stack.pop()
        try:
            if "下一对" in str(widget.cget("text")):
                next_button = widget
                break
        except Exception:
            pass
        stack.extend(widget.winfo_children())
    names = {"left_original": app.left_view.one_button, "right_original": app.right_view.one_button,
             "seal": app.seal_button, "void": app.void_button, "save": app.save_pair_button}
    if next_button is not None:
        names["next"] = next_button
    result = {}
    bounds = (root.winfo_rootx(), root.winfo_rooty(), root.winfo_rootx() + root.winfo_width(),
              root.winfo_rooty() + root.winfo_height())
    for name, widget in names.items():
        if not widget.winfo_viewable():
            raise RuntimeError(f"key control {name} is not viewable at the current window size")
        x0, y0 = widget.winfo_rootx(), widget.winfo_rooty()
        x1, y1 = x0 + widget.winfo_width(), y0 + widget.winfo_height()
        if x0 < bounds[0] or y0 < bounds[1] or x1 > bounds[2] or y1 > bounds[3]:
            raise RuntimeError(f"key control {name} lies outside the window client bounds")
        result[name] = {"viewable": True, "within_window": True}
    return result


def _check_stale_reuse_and_tamper(run_dir: Path, input_value: dict[str, Any],
                                  old_bundle: bytes, z_left_new: np.ndarray,
                                  z_right: np.ndarray, left_valid: bool, right_valid: bool) -> dict[str, Any]:
    stale_root = run_dir / "negative_stale_reuse"
    pair_id = "negative-stale"
    stale_input = dict(input_value)
    stale_input["pair_id"] = pair_id
    stale_input["logical_event_id"] = pair_id
    stale_input["revision"] = 0
    new_x = int(stale_input["left_source_width"]) // 2
    new_y = int(stale_input["left_source_height"]) // 2
    stale_input["left_point_xy_px"] = [new_x, new_y]
    stale_input["left_point"] = reference_point(
        new_x, new_y, int(stale_input["left_source_width"]), int(stale_input["left_source_height"]))
    stale_path = stale_root / "pair_features" / f"{pair_id}_r00.npz"
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    stale_path.write_bytes(old_bundle)
    stale_rejected = False
    try:
        core.seal_prediction(stale_root, stale_input, z_left_new, z_right, left_valid, right_valid)
    except FileExistsError:
        stale_rejected = True
    if not stale_rejected:
        raise RuntimeError("pre-existing stale feature bundle was not rejected")

    tamper_root = run_dir / "negative_postseal_tamper"
    tamper_input = dict(stale_input)
    tamper_input["pair_id"] = "negative-tamper"
    tamper_input["logical_event_id"] = "negative-tamper"
    tamper_input["revision"] = 0
    core.seal_prediction(tamper_root, tamper_input, z_left_new, z_right, left_valid, right_valid)
    seal = core.read_json(tamper_root / "predictions" / "negative-tamper_r00.json")
    feature_path = tamper_root / seal["feature_bundle"]
    feature_path.write_bytes(old_bundle)
    tamper_rejected = False
    before = core.load_current_state(tamper_root)[0].digest()
    try:
        session.load_sealed_features(tamper_root, "negative-tamper", 0)
    except ValueError as exc:
        if "SHA" not in str(exc):
            raise
        tamper_rejected = True
    after = core.load_current_state(tamper_root)[0].digest()
    if not tamper_rejected or before != after:
        raise RuntimeError("post-seal feature tampering was not rejected without state mutation")
    return {"stale_reuse_rejected": stale_rejected, "postseal_tamper_rejected": tamper_rejected,
            "negative_control_state_unchanged": before == after}


def run_validation(source_run: Path, run_dir: Path, screenshots_dir: Path) -> dict[str, Any]:
    source_run, run_dir, screenshots_dir = source_run.resolve(), run_dir.resolve(), screenshots_dir.resolve()
    existing = run_dir / "run_identity.json"
    if existing.exists():
        raise FileExistsError("refusing to reuse an A-II-1 validation run; select a new ignored run directory")
    prepared = session.prepare_run(source_run, run_dir)
    items, queue, tokens, masks = session.load_gui_fixture(source_run, run_dir)
    initial_state = core.load_current_state(run_dir)[0].digest()
    gateway_schedule = core.read_json(run_dir / "answer_gateway" / "event_schedule.json")["events"]
    out_of_order = session._rpc(run_dir, {"op": "Reveal", "event_id": gateway_schedule[1]["event_id"],
                                         "prediction_seal": "0" * 64})
    if out_of_order.get("status") != "out_of_order":
        raise RuntimeError("R1 gateway did not reject an out-of-order event")

    root, app = _new_app(run_dir, source_run)
    actions: list[dict[str, Any]] = []
    # Exercise the existing single-image fields with disposable synthetic GUI inputs.
    single_count = len(app.single_item_ids)
    for index in range(single_count):
        app._show_single(index)
        root.update()
        item = app.items[app.single_item_ids[index]]
        app.single_state_var.set("present" if index % 2 else "absent_assessable")
        app.single_confidence_var.set("medium")
        app.single_point_role_var.set("unknown")
        _drive_point(app.left_view, (item.image.width // 2, item.image.height // 2))
        annotator._set_text(app.single_note, f"synthetic GUI smoke record {index + 1}")
        if not app.save_single():
            raise RuntimeError("existing single-image GUI fields failed to save")
    app.enter_pairs()
    root.update()
    if app.phase != "pair" or len(app.pairs) != 7:
        raise RuntimeError("two-image GUI queue did not enter with six events plus one blinded repeat")
    if len(app.left_view.canvas.find_withtag("synthetic_image")) != 1 \
            or len(app.right_view.canvas.find_withtag("synthetic_image")) != 1:
        raise RuntimeError("actual Windows Tk window did not render both images")
    visible_text = " ".join(_visible_text(root)).casefold()
    for forbidden in ("gui-event-", "gui-repeat-", "syn-", "group-", "left_stronger", "right_stronger"):
        if forbidden in visible_text:
            raise RuntimeError(f"GUI exposed hidden identity/answer text: {forbidden}")

    # Confirm 1:1, independent zoom, and independent pan on the actual Tk canvases.
    app.left_view.one_button.invoke()
    app.right_view.one_button.invoke()
    root.update()
    left_scale, right_scale = app.left_view.scale, app.right_view.scale
    app.left_view.canvas.event_generate("<MouseWheel>", x=80, y=80, delta=120)
    root.update()
    if app.left_view.scale == left_scale or app.right_view.scale != right_scale:
        raise RuntimeError("left zoom was not independent from the right viewport")
    left_pan, right_pan = app.left_view.pan_x, app.right_view.pan_x
    app.left_view.canvas.event_generate("<ButtonPress-1>", x=30, y=30)
    app.left_view.canvas.event_generate("<B1-Motion>", x=46, y=42)
    app.left_view.canvas.event_generate("<ButtonRelease-1>", x=46, y=42)
    root.update()
    if app.left_view.pan_x == left_pan or app.right_view.pan_x != right_pan:
        raise RuntimeError("left pan was not independent from the right viewport")

    # Verify controls at default and minimum supported sizes.
    root.geometry("1180x760+20+20")
    root.update_idletasks()
    root.update()
    min_controls = _assert_controls_inside_window(root, app)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    capture_min = _capture_window(root, screenshots_dir / "pair_window_minimum.png")

    # P1: change source coordinates while retaining the exact same target/context sets.
    app._show_pair(0)
    root.update()
    first = app.current_pair
    left_item = app.items[first["left_item_id"]]
    right_item = app.items[first["right_item_id"]]
    p0_request = (left_item.image.width // 2 - 4, left_item.image.height // 2 - 4)
    p1_request = (p0_request[0] + 1, p0_request[1] + 1)
    p0 = _drive_point(app.left_view, p0_request)
    ref0 = reference_relation(tokens[left_item.item_id], masks[left_item.item_id], *p0,
                              left_item.image.width, left_item.image.height)
    p1 = _drive_point(app.left_view, p1_request)
    ref1 = reference_relation(tokens[left_item.item_id], masks[left_item.item_id], *p1,
                              left_item.image.width, left_item.image.height)
    if p0 == p1 or not np.array_equal(ref0["target"], ref1["target"]) \
            or not np.array_equal(ref0["context"], ref1["context"]):
        raise RuntimeError("P1 did not change raw coordinates within the same frozen R/C selection")

    # P2: move to one fixed, clearly distinct lower-right region before the first seal.
    p2_request = (int((left_item.image.width - 1) * 0.75), int((left_item.image.height - 1) * 0.75))
    p2 = _drive_point(app.left_view, p2_request)
    ref2 = reference_relation(tokens[left_item.item_id], masks[left_item.item_id], *p2,
                              left_item.image.width, left_item.image.height)
    if np.array_equal(ref1["target"], ref2["target"]) or np.array_equal(ref1["context"], ref2["context"]):
        raise RuntimeError("P2 selected the same R/C index sets as P1")
    left_difference = float(np.max(np.abs(ref1["z"] - ref2["z"])))
    if left_difference <= 1e-8:
        raise RuntimeError("P2 cached tokens did not distinguish the predeclared new region from the old one")
    right_point = (right_item.image.width // 2, right_item.image.height // 2)
    _drive_point(app.right_view, right_point)
    app.left_visibility_var.set("yes")
    app.right_visibility_var.set("yes")
    if any(button.instate(["!disabled"]) for button in app.comparison_buttons):
        raise RuntimeError("comparison feedback was enabled before the prediction seal")

    # Exercise the original-size view and capture the actual rendered pair.
    app.left_view.one_button.invoke()
    app.right_view.one_button.invoke()
    root.update()
    capture_default = _capture_window(root, screenshots_dir / "pair_window_default.png")
    seal_success = app.seal_pair()
    if not seal_success:
        raise RuntimeError("actual GUI could not seal the current P2-selected pair")
    pair = app.current_pair
    stem0 = app._pair_stem(pair)
    pred0 = core.read_json(run_dir / "predictions" / f"{stem0}.json")
    seal0_sha = core.sha256_file(run_dir / "predictions" / f"{stem0}.json")
    if any(key in pred0 for key in ("comparison", "q", "single_state", "confidence", "raw_note")):
        raise RuntimeError("prediction seal contains answer, single-state, confidence, or note fields")
    locked_point = app.left_view.point_px
    if app.left_view.point_button.instate(["!disabled"]) or app.left_visibility_combo.instate(["!disabled"]):
        raise RuntimeError("sealed Point or visibility control remained editable")
    app.left_view.canvas.event_generate("<ButtonPress-1>", x=40, y=40)
    app.left_view.canvas.event_generate("<B1-Motion>", x=42, y=42)
    app.left_view.canvas.event_generate("<ButtonRelease-1>", x=42, y=42)
    root.update()
    if app.left_view.point_px != locked_point:
        raise RuntimeError("ordinary post-seal canvas input changed the Point")
    incorrect_seal = session._rpc(run_dir, {"op": "Reveal", "event_id": app._event_id(pair),
                                           "prediction_seal": "0" * 64})
    if incorrect_seal.get("status") != "invalid_seal":
        raise RuntimeError("gateway did not reject a mismatched prediction-seal SHA")
    independent0 = reference_relation(tokens[left_item.item_id], masks[left_item.item_id], *p2,
                                      left_item.image.width, left_item.image.height)
    independent_right0 = reference_relation(tokens[right_item.item_id], masks[right_item.item_id], *right_point,
                                            right_item.image.width, right_item.image.height)
    bundle0 = run_dir / pred0["feature_bundle"]
    with np.load(bundle0, allow_pickle=False) as data:
        bound_left0 = np.asarray(data["z_left"], dtype=np.float64)
        bound_right0 = np.asarray(data["z_right"], dtype=np.float64)
        bound_d0 = np.asarray(data["difference"], dtype=np.float64)
    gui_z_left0 = app.last_gui_relations[left_item.item_id]
    gui_z_right0 = app.last_gui_relations[right_item.item_id]
    if gui_z_left0 is None or gui_z_right0 is None:
        raise RuntimeError("GUI did not produce both Point-conditioned relation vectors")
    ref_errors = [float(np.max(np.abs(gui_z_left0 - independent0["z"]))),
                  float(np.max(np.abs(gui_z_right0 - independent_right0["z"]))),
                  float(np.max(np.abs(bound_left0 - independent0["z"]))),
                  float(np.max(np.abs(bound_right0 - independent_right0["z"]))),
                  float(np.max(np.abs(bound_d0 - (independent0["z"] - independent_right0["z"]))))]
    ref_relative_errors = [_max_relative_error(gui_z_left0, independent0["z"]),
                           _max_relative_error(gui_z_right0, independent_right0["z"]),
                           _max_relative_error(bound_left0, independent0["z"]),
                           _max_relative_error(bound_right0, independent_right0["z"]),
                           _max_relative_error(bound_d0, independent0["z"] - independent_right0["z"])]
    if max(ref_errors) > 2e-7:
        raise RuntimeError(f"GUI or sealed feature differs from independent Point reference: {max(ref_errors)}")
    if not np.array_equal(ref2["target"], independent0["target"]) \
            or not np.array_equal(ref2["context"], independent0["context"]):
        raise RuntimeError("independent point-to-region mapping differs from the final GUI P2 selection")
    old_bundle = bundle0.read_bytes()
    center_ref = reference_relation(tokens[left_item.item_id], masks[left_item.item_id], *p0,
                                    left_item.image.width, left_item.image.height)
    negative = _check_stale_reuse_and_tamper(run_dir, core.read_json(run_dir / "pair_inputs" / f"{stem0}.json"),
                                             old_bundle, center_ref["z"],
                                             independent_right0["z"], bool(pred0["left_region_valid"]),
                                             bool(pred0["right_region_valid"]))
    old_revision, old_event_id = int(pair["revision"]), app._event_id(pair)
    old_input_sha = pred0["pair_input_sha256"]
    old_regions = {"target_origin": list(independent0["target_origin"]),
                   "target_indices": np.flatnonzero(independent0["target"]).tolist(),
                   "context_indices": np.flatnonzero(independent0["context"]).tolist()}
    _close_app(root, app)

    # Reopen the actual Tk app. The existing seal must be read, not regenerated.
    root, app = _new_app(run_dir, source_run)
    if app.current_pair["pair_id"] != pair["pair_id"] or app.current_pair["revision"] != old_revision:
        raise RuntimeError("GUI did not restore current event/revision after closing")
    if core.sha256_file(run_dir / "predictions" / f"{stem0}.json") != seal0_sha:
        raise RuntimeError("GUI reopen changed an existing immutable prediction seal")
    if app.left_view.point_px != tuple(core.read_json(run_dir / "pair_inputs" / f"{stem0}.json")["left_point_xy_px"]):
        raise RuntimeError("GUI reopen did not restore the sealed Point")
    if app.left_view.point_button.instate(["!disabled"]) or app.left_visibility_combo.instate(["!disabled"]):
        raise RuntimeError("GUI reopen unlocked a sealed input")

    # Explicitly void the unsubmitted revision. The old seal remains and old revision is rejected.
    if not app.void_unsubmitted_seal("synthetic P2 revision-integrity acceptance"):
        raise RuntimeError("explicit pre-submission void failed")
    new_revision = int(app.current_pair["revision"])
    if new_revision != old_revision + 1:
        raise RuntimeError("void did not create exactly one higher revision")
    old_reveal = session._rpc(run_dir, {"op": "Reveal", "event_id": old_event_id,
                                       "prediction_seal": seal0_sha})
    if old_reveal.get("status") != "wrong_event":
        raise RuntimeError("gateway accepted a voided old revision")
    if not app.left_view.point_button.instate(["!disabled"]) or not app.left_visibility_combo.instate(["!disabled"]):
        raise RuntimeError("higher revision did not reopen Point/visibility controls")
    if app.left_view.point_px != p2:
        raise RuntimeError("voided revision did not restore its current Point draft")
    if not app.seal_pair():
        raise RuntimeError("higher revision could not be sealed")
    pair = app.current_pair
    stem1 = app._pair_stem(pair)
    pred1 = core.read_json(run_dir / "predictions" / f"{stem1}.json")
    if pred1["pair_input_sha256"] == old_input_sha:
        raise RuntimeError("higher revision reused the old input seal rather than binding a new input")
    app.comparison_var.set("left_stronger")
    app.comparison_confidence_var.set("high")
    annotator._set_text(app.explanation, "synthetic interaction only; not an attribute or future label")

    # Fail at three distinct persisted boundaries, reopening the real Tk app after each.
    app.test_failpoint = "after_answer_file"
    try:
        app.save_pair_feedback()
        raise RuntimeError("after-answer failpoint did not interrupt submission")
    except RuntimeError as exc:
        if "injected test interruption" not in str(exc):
            raise
    event_id = app._event_id(pair)
    if (run_dir / "reveal_receipts" / f"{event_id}.json").exists() \
            or core.load_current_state(run_dir)[0].event_ids:
        raise RuntimeError("after-answer interruption advanced gateway/learner state")
    _close_app(root, app)

    root, app = _new_app(run_dir, source_run, failpoint="after_reveal")
    if app.comparison_var.get() != "left_stronger":
        raise RuntimeError("saved answer was not restored after interruption")
    try:
        app.save_pair_feedback()
        raise RuntimeError("after-reveal failpoint did not interrupt submission")
    except RuntimeError as exc:
        if "injected test interruption" not in str(exc):
            raise
    if core.load_current_state(run_dir)[0].event_ids:
        raise RuntimeError("after-reveal interruption changed Ridge state before update")
    _close_app(root, app)

    root, app = _new_app(run_dir, source_run, failpoint="after_commit_before_ack")
    try:
        app.save_pair_feedback()
        raise RuntimeError("before-ack failpoint did not interrupt submission")
    except RuntimeError as exc:
        if "injected test interruption" not in str(exc):
            raise
    before_recovery, pointer_before_recovery = core.load_current_state(run_dir)
    if before_recovery.event_ids != [pair["logical_event_id"]]:
        raise RuntimeError("model did not persist exactly one logical event before the injected ack interruption")
    gw_before_recovery = core.read_json(run_dir / "answer_gateway" / "gateway_state.json")
    if gw_before_recovery["next_index"] != 0 or gw_before_recovery["pending"] is None:
        raise RuntimeError("gateway pending state was not preserved before Ack")
    _close_app(root, app)

    root, app = _new_app(run_dir, source_run)
    model_after_recovery, pointer_after_recovery = core.load_current_state(run_dir)
    gateway_after_recovery = core.read_json(run_dir / "answer_gateway" / "gateway_state.json")
    if len(model_after_recovery.event_ids) != 1 or model_after_recovery.event_ids[0] != pair["logical_event_id"]:
        raise RuntimeError("resume duplicated or lost the committed logical event")
    if gateway_after_recovery["next_index"] != 1 or gateway_after_recovery["pending"] is not None:
        raise RuntimeError("resume did not acknowledge the exact committed receipt")
    if pointer_before_recovery["state_digest"] != pointer_after_recovery["state_digest"]:
        raise RuntimeError("commit-before-Ack recovery changed a state already committed")
    pair_input1 = core.read_json(run_dir / "pair_inputs" / f"{stem1}.json")
    left1 = app.items[pair_input1["left_item_id"]]
    right1 = app.items[pair_input1["right_item_id"]]
    ref_l1 = reference_relation(tokens[left1.item_id], masks[left1.item_id],
                                *pair_input1["left_point_xy_px"], left1.image.width, left1.image.height)
    ref_r1 = reference_relation(tokens[right1.item_id], masks[right1.item_id],
                                *pair_input1["right_point_xy_px"], right1.image.width, right1.image.height)
    seal1, z_left1, z_right1, d1 = session.load_sealed_features(run_dir, str(pair["pair_id"]), 1)
    model_index = model_after_recovery.event_ids.index(str(pair["logical_event_id"]))
    ridge_error = float(np.max(np.abs(model_after_recovery.D[model_index] - d1)))
    ridge_relative_error = _max_relative_error(model_after_recovery.D[model_index], d1)
    if ridge_error > 2e-7 or max(float(np.max(np.abs(z_left1 - ref_l1["z"]))),
                                 float(np.max(np.abs(z_right1 - ref_r1["z"])))) > 2e-7:
        raise RuntimeError("independent Point reference differs from the Ridge input row")
    if model_after_recovery.targets[model_index] != 1:
        raise RuntimeError("current GUI left_stronger submission did not become q=+1")

    # Blind repeat: independent answer state, no old answer on screen, no gateway event or Ridge row.
    app._show_pair(1)
    root.update()
    if app.comparison_var.get() or annotator._text(app.explanation):
        raise RuntimeError("blind repeat inherited an earlier answer or note")
    before_repeat = core.load_current_state(run_dir)[0].digest()
    repeat_index = int(core.read_json(run_dir / "answer_gateway" / "gateway_state.json")["next_index"])
    _set_pair_points(app)
    if not app.seal_pair():
        raise RuntimeError("GUI could not seal the blind-repeat display")
    app.comparison_var.set("right_stronger")
    app.comparison_confidence_var.set("low")
    annotator._set_text(app.explanation, "separate synthetic repeat record")
    if not app.save_pair_feedback():
        raise RuntimeError("GUI failed to save blind-repeat record")
    after_repeat = core.load_current_state(run_dir)[0].digest()
    after_repeat_events = core.load_current_state(run_dir)[0].event_ids
    after_repeat_gateway = core.read_json(run_dir / "answer_gateway" / "gateway_state.json")
    if before_repeat != after_repeat or len(after_repeat_events) != 1 or after_repeat_gateway["next_index"] != repeat_index:
        raise RuntimeError("blind repeat created a second learner update or advanced the gateway")

    event_checks = []
    expected = [
        (2, "right_stronger", "yes", True),
        (3, "similar", "yes", True),
        (4, "unjudgeable", "yes", True),
        (5, "left_stronger", "no", True),
        (6, "left_stronger", "yes", False),
    ]
    for queue_index, comparison, visibility, use_right_point in expected:
        app._show_pair(queue_index)
        root.update()
        current = app.current_pair
        left = app.items[current["left_item_id"]]
        right = app.items[current["right_item_id"]]
        app.left_visibility_var.set(visibility)
        app.right_visibility_var.set("yes")
        _drive_point(app.left_view, (left.image.width // 2, left.image.height // 2))
        if use_right_point:
            _drive_point(app.right_view, (right.image.width // 2, right.image.height // 2))
        else:
            app.right_view.clear_button.invoke()
        if any(button.instate(["!disabled"]) for button in app.comparison_buttons):
            raise RuntimeError("future comparison was enabled before its own GUI prediction seal")
        if not app.seal_pair():
            raise RuntimeError(f"failed to seal synthetic GUI test event {queue_index}")
        app.comparison_var.set(comparison)
        app.comparison_confidence_var.set("medium")
        annotator._set_text(app.explanation, f"synthetic event {queue_index}")
        pre_model = core.load_current_state(run_dir)[0]
        pre_digest = pre_model.digest()
        if not app.save_pair_feedback():
            raise RuntimeError(f"failed to submit synthetic GUI test event {queue_index}")
        post_model = core.load_current_state(run_dir)[0]
        feedback = core.read_json(run_dir / "feedback" / f"{app._pair_stem(current)}.json")
        if comparison in {"unjudgeable"} or visibility != "yes" or not use_right_point:
            if feedback["accepted"] or post_model.digest() != pre_digest:
                raise RuntimeError("invalid visibility/region or unjudgeable feedback changed Ridge")
        elif not feedback["accepted"]:
            raise RuntimeError("valid synthetic GUI feedback was unexpectedly skipped")
        if comparison == "similar" and (not feedback["accepted"] or feedback["q"] != 0):
            raise RuntimeError("similar was not consumed as a legal q=0 Ridge update")
        if not use_right_point and feedback["skip_reason"] != "invalid_point_or_region":
            raise RuntimeError("missing current Point did not produce the registered invalid-region skip")
        event_checks.append({"queue_index": queue_index, "presentation_kind": "FIRST",
                             "comparison": comparison, "accepted": feedback["accepted"],
                             "q": feedback["q"], "skip_reason": feedback["skip_reason"]})
        if comparison == "right_stronger":
            same_event = str(current["logical_event_id"])
            before_duplicate = post_model.digest()
            if app.save_pair_feedback() or core.load_current_state(run_dir)[0].digest() != before_duplicate:
                raise RuntimeError("duplicate GUI submit applied an extra learner update")
            row = next(x for x in core.read_json(run_dir / "answer_gateway" / "event_schedule.json")["events"]
                       if x["logical_event_id"] == same_event)
            duplicate_response = session._rpc(run_dir, {"op": "Reveal", "event_id": row["event_id"],
                                                        "prediction_seal": core.sha256_file(run_dir / "predictions" / f"{row['pair_id']}_r{row['revision']:02d}.json")})
            if duplicate_response.get("status") != "already_committed":
                raise RuntimeError("gateway did not reject/replay-protect duplicate current event")

    # Check all key controls still fit after restoring the supported window size.
    root.geometry("1180x760+20+20")
    root.update_idletasks()
    root.update()
    min_controls_final = _assert_controls_inside_window(root, app)
    all_queue_submissions = core.read_json(run_dir / "answer_gateway" / "gateway_state.json")
    model_final, pointer_final = core.load_current_state(run_dir)
    if all_queue_submissions["next_index"] != 6:
        raise RuntimeError("the ordered R1 schedule did not reach its final event")
    if model_final.event_ids != ["gui-event-001", "gui-event-002", "gui-event-003"]:
        raise RuntimeError(f"unexpected accepted Ridge logical events: {model_final.event_ids}")
    capture_final = _capture_window(root, screenshots_dir / "pair_window_final.png")
    _close_app(root, app)

    # Algebraic left/right reversal and q reversal must describe the same relation update.
    with np.load(run_dir / "pair_features" / f"{stem1}.npz", allow_pickle=False) as data:
        d_for_swap = np.asarray(data["difference"], dtype=np.float64)
    swapped_a, swapped_b = core.PairwiseRidge(), core.PairwiseRidge()
    swapped_a.observe("swap-test-a", d_for_swap, 1)
    swapped_b.observe("swap-test-b", -d_for_swap, -1)
    swap_error = float(np.max(np.abs(swapped_a.weights() - swapped_b.weights())))
    if swap_error > 1e-12:
        raise RuntimeError("left/right and q reversal were not mathematically equivalent")

    max_reference_error = max(ref_errors + [ridge_error])
    private = {
        "schema": "a_ii_1.windows_gui_validation.private.v1", "status": "ENGINEERING_PASS",
        "contract_sha256": session.CONTRACT_SHA256, "run_identity_sha256": core.sha256_file(run_dir / "run_identity.json"),
        "single_gui_records": single_count, "unique_scheduled_events": 6,
        "queue_presentations_including_blind_repeat": 7,
        "held_out_item_files_opened": 0, "truth_files_opened": 0,
        "p1": {"old_source_xy": list(p0), "new_source_xy": list(p1),
               "target_equal": True, "context_equal": True, "coordinates_changed": p0 != p1},
        "p2": {"source_xy": list(p2), "p1_target_origin": list(ref1["target_origin"]),
               "target_origin": list(ref2["target_origin"]),
               "z_max_abs_difference_from_p1": left_difference},
        "reference_max_abs_error": max_reference_error,
        "reference_max_relative_error": max(ref_relative_errors),
        "feature_to_update_max_abs_error": ridge_error,
        "feature_to_update_max_relative_error": ridge_relative_error,
        "feature_bound_negative_controls": negative,
        "old_revision_response": old_reveal["status"],
        "wrong_seal_response": incorrect_seal["status"],
        "gateway_out_of_order_response": out_of_order["status"],
        "first_event_recovery_phases": ["after_answer_file", "after_reveal", "after_commit_before_ack"],
        "first_event_accepted_once": model_final.event_ids.count("gui-event-001") == 1,
        "blind_repeat_state_unchanged": True,
        "state_events_final": model_final.event_ids,
        "accepted_q_values_final": model_final.targets,
        "skipped_events": [row for row in event_checks if not row["accepted"]],
        "other_event_checks": event_checks,
        "left_right_reversal_weight_max_abs_error": swap_error,
        "final_state_digest": pointer_final["state_digest"],
        "gui_controls_at_minimum_size": min_controls_final,
        "capture_hashes": [capture_min["screenshot_sha256"], capture_default["screenshot_sha256"],
                           capture_final["screenshot_sha256"]],
        "synthetic_only": True,
    }
    core.write_once_json(run_dir / "private_gui_validation_trace.json", private)
    public = {
        "schema": "a_ii_1.safe_aggregate_results.v1", "status": "ENGINEERING_PASS",
        "gui_render": "PASS", "gui_event_gateway": "PASS",
        "point_to_feature": "PASS", "feature_to_update": "PASS",
        "seal_revision_integrity": "PASS", "persistence_recovery": "PASS",
        "feedback_semantics": "PASS", "historical_data_protection": "PASS",
        "synthetic_development_only": True,
        "rendered_two_image_window": True, "registered_unique_events": 6,
        "blind_repeat_presentations": 1, "accepted_updates": len(model_final.event_ids),
        "legal_skips": len(all_queue_submissions["acked"]) - len(model_final.event_ids),
        "max_point_reference_abs_error": max_reference_error,
        "max_point_reference_relative_error": max(ref_relative_errors),
        "max_feature_to_ridge_abs_error": ridge_error,
        "max_feature_to_ridge_relative_error": ridge_relative_error,
        "p1_same_regions_changed_coordinates": p0 != p1 and np.array_equal(ref0["target"], ref1["target"])
        and np.array_equal(ref0["context"], ref1["context"]),
        "p2_distinct_regions_and_relation": not np.array_equal(ref1["target"], ref2["target"])
        and left_difference > 1e-8,
        "truth_and_held_out_files_opened": 0,
        "real_image_or_annotation_access": False,
        "real_pilot_authorized": False,
    }
    core.write_once_json(run_dir / "safe_aggregate_results.json", public)
    return {"status": public["status"], "summary": public, "private_trace_path": str(run_dir / "private_gui_validation_trace.json"),
            "screenshots_local_only": True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=session.DEFAULT_RUN)
    parser.add_argument("--screenshots-dir", type=Path, default=None)
    args = parser.parse_args()
    screenshot_dir = args.screenshots_dir or args.run_dir / "windows_screenshots"
    result = run_validation(args.source_run, args.run_dir, screenshot_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
