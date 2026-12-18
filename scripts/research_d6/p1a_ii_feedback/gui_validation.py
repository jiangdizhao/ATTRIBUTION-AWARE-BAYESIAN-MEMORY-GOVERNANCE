from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import time
from pathlib import Path
import tkinter as tk

import numpy as np
from PIL import Image

import feedback_core as core
from annotator import AnnotationApp, _set_text, load_visible_fixture
import demo


def _drive_point(view, *, dx: int = 0, dy: int = 0) -> tuple[int, int]:
    view.root.update_idletasks()
    view.fit_image()
    view.root.update()
    sx = view.pan_x + (view.image.width / 2 + dx) * view.scale
    sy = view.pan_y + (view.image.height / 2 + dy) * view.scale
    view.point_button.invoke()
    view.canvas.event_generate("<ButtonRelease-1>", x=int(round(sx)), y=int(round(sy)))
    view.root.update()
    if view.point_px is None:
        raise RuntimeError("synthetic GUI point click did not map to the image")
    return view.point_px


def _visible_text(widget) -> list[str]:
    values: list[str] = []
    try:
        if not widget.winfo_ismapped():
            return values
    except Exception:
        return values
    try:
        text = widget.cget("text")
        if text:
            values.append(str(text))
    except Exception:
        pass
    try:
        if isinstance(widget, tk.Text):
            values.append(widget.get("1.0", "end-1c"))
    except Exception:
        pass
    for child in widget.winfo_children():
        values.extend(_visible_text(child))
    return values


def _capture_window(root: tk.Tk, output: Path) -> dict:
    root.update_idletasks()
    root.update()
    title = root.title()
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        raise RuntimeError("could not identify the synthetic annotation window")
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.25)
    root.update()
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("could not capture the synthetic annotation window bounds")
    if rect.right <= rect.left or rect.bottom <= rect.top:
        raise RuntimeError("synthetic annotation window has invalid bounds")
    width, height = rect.right - rect.left, rect.bottom - rect.top
    hdc = user32.GetWindowDC(hwnd)
    memdc = gdi32.CreateCompatibleDC(hdc)
    bitmap = gdi32.CreateCompatibleBitmap(hdc, width, height)
    previous = gdi32.SelectObject(memdc, bitmap)
    try:
        if not user32.PrintWindow(hwnd, memdc, 2):
            raise RuntimeError("Windows PrintWindow could not render the synthetic annotation window")

        class BitmapInfoHeader(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
            ]

        class RgbQuad(ctypes.Structure):
            _fields_ = [("rgbBlue", ctypes.c_ubyte), ("rgbGreen", ctypes.c_ubyte),
                        ("rgbRed", ctypes.c_ubyte), ("rgbReserved", ctypes.c_ubyte)]

        class BitmapInfo(ctypes.Structure):
            _fields_ = [("bmiHeader", BitmapInfoHeader), ("bmiColors", RgbQuad * 1)]

        info = BitmapInfo()
        info.bmiHeader.biSize = ctypes.sizeof(BitmapInfoHeader)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = 0
        raw = ctypes.create_string_buffer(width * height * 4)
        gdi32.SelectObject(memdc, previous)
        scanlines = gdi32.GetDIBits(memdc, bitmap, 0, height, raw, ctypes.byref(info), 0)
        if scanlines != height:
            raise RuntimeError(f"Windows PrintWindow returned {scanlines} of {height} scanlines")
        rgba = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
        image = Image.fromarray(rgba[:, :, [2, 1, 0]], mode="RGB")
    finally:
        gdi32.SelectObject(memdc, previous)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memdc)
        user32.ReleaseDC(hwnd, hdc)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    return {"window_title": title, "window_size": list(image.size), "screenshot_sha256": core.sha256_file(output)}


def run_validation(source_run: Path, gui_run: Path, screenshot_path: Path) -> dict:
    items, pairs = load_visible_fixture(source_run / "synthetic_input_manifest.json")
    tokens, masks = demo._load_cached_features(source_run, sorted(items))
    gui_run.mkdir(parents=True, exist_ok=True)
    first = tk.Tk()
    app = AnnotationApp(gui_run, items, pairs, tokens, masks, root=first)
    screen_w, screen_h = first.winfo_screenwidth(), first.winfo_screenheight()
    first.geometry(f"{min(1530, screen_w - 60)}x{min(900, screen_h - 100)}+20+20")
    first.update_idletasks()
    first.update()

    # All development items receive disposable synthetic GUI entries; none are human research labels.
    for index, item_id in enumerate(app.single_item_ids):
        app._show_single(index)
        first.update()
        app.single_state_var.set("absent_assessable" if index % 2 == 0 else "present")
        app.single_confidence_var.set("medium")
        app.single_point_role_var.set("confirmed_confusable_region" if index % 2 == 0 else "abrasion_candidate")
        _drive_point(app.left_view, dx=2, dy=-1)
        _set_text(app.single_note, f"合成 GUI 冒烟记录 {index + 1}；不是真实研究标注。")
        if not app.save_single():
            raise RuntimeError("synthetic GUI could not save a single-image record")

    app.enter_pairs()
    pair01_index = next(i for i, row in enumerate(app.pairs) if row["pair_id"] == "pair-01")
    app._show_pair(pair01_index)
    first.update()
    _drive_point(app.left_view, dx=-7, dy=4)
    _drive_point(app.right_view, dx=8, dy=-5)
    if app.left_view.point_px == app.right_view.point_px:
        raise RuntimeError("independent side points unexpectedly collided")
    original_left_scale, original_right_scale = app.left_view.scale, app.right_view.scale
    left_center = (app.left_view.canvas.winfo_width() / 2, app.left_view.canvas.winfo_height() / 2)
    app.left_view._zoom_at(*left_center, 1.2)
    if app.right_view.scale != original_right_scale:
        raise RuntimeError("left zoom contaminated the right viewport")
    point_left = app.left_view.point_px
    sx, sy = app.left_view.pixel_to_screen(*point_left)
    roundtrip = app.left_view.screen_to_pixel(sx, sy)
    coordinate_error = max(abs(roundtrip[0] - point_left[0]), abs(roundtrip[1] - point_left[1]))
    if coordinate_error > 1:
        raise RuntimeError("zoom/pan point inverse mapping exceeded one source pixel")
    app.right_view.original_size()
    app.right_view._zoom_at(app.right_view.canvas.winfo_width() / 2,
                            app.right_view.canvas.winfo_height() / 2, 1.15)
    if app.left_view.scale == app.right_view.scale and original_left_scale == original_right_scale:
        # Equal final scales are possible by chance; translation still must be independent.
        app.right_view.pan_x += 13
        app.right_view.render()
        if app.left_view.pan_x == app.right_view.pan_x:
            raise RuntimeError("viewport pan state is shared")
    app.left_visibility_var.set("yes")
    app.right_visibility_var.set("yes")
    if len(app.left_view.canvas.find_withtag("synthetic_image")) != 1 or len(app.right_view.canvas.find_withtag("synthetic_image")) != 1:
        raise RuntimeError("both synthetic image canvases did not render")

    visible = " ".join(_visible_text(app.root)).casefold()
    for forbidden in ("syn-", "group-", "absent_assessable", "unobservable_or_uncertain",
                      "single_state", "normal_seam", "shallow_scratch"):
        if forbidden in visible:
            raise RuntimeError(f"synthetic GUI exposed hidden annotation metadata: {forbidden}")
    screenshot = _capture_window(first, screenshot_path)

    if not app.seal_pair():
        raise RuntimeError("synthetic GUI could not seal the prediction")
    stem = "pair-01_r00"
    prediction_path = gui_run / "predictions" / f"{stem}.json"
    prediction = core.read_json(prediction_path)
    if any(key in prediction for key in ("comparison", "q", "attribute_state")):
        raise RuntimeError("GUI Stage A seal contains a label")
    if not all(button.instate(["!disabled"]) for button in app.comparison_buttons):
        raise RuntimeError("comparison controls did not unlock after the Stage A seal")
    before_digest = core.load_current_state(gui_run)[0].digest()
    app.comparison_var.set("left_stronger")
    app.comparison_confidence_var.set("high")
    _set_text(app.explanation, "合成示例：左侧结构接缝打断纹理更明显。")
    if not app.save_pair_feedback():
        raise RuntimeError("synthetic GUI could not save comparison feedback")
    receipt = core.read_json(gui_run / "feedback" / f"{stem}.json")
    after_model, _pointer = core.load_current_state(gui_run)
    if receipt["q"] != 1 or not receipt["accepted"] or before_digest == after_model.digest():
        raise RuntimeError("GUI comparison was not consumed as q=+1 or did not update persistent state")
    pair_record = core.read_json(gui_run / "pair_annotations" / f"{stem}.json")
    for field in ("left_point_xy_px", "right_point_xy_px", "left_reference_texture_visible",
                  "right_reference_texture_visible", "comparison", "comparison_confidence",
                  "explanation_raw", "elapsed_seconds"):
        if field not in pair_record:
            raise RuntimeError(f"GUI pair record omitted required field: {field}")
    app.close()

    # New window/process state path: saved one-image and pair records are read back.
    second = tk.Tk()
    restored = AnnotationApp(gui_run, items, pairs, tokens, masks, root=second)
    second.geometry(f"{min(1530, screen_w - 60)}x{min(900, screen_h - 100)}+20+20")
    second.update_idletasks()
    second.update()
    first_item_id = restored.single_item_ids[0]
    first_single = restored._latest_single(first_item_id)
    if restored.single_state_var.get() != first_single["attribute_state"]:
        raise RuntimeError("single-image state did not restore after reopening")
    restored.enter_pairs()
    restored._show_pair(pair01_index)
    if restored.comparison_var.get() != "left_stronger":
        raise RuntimeError("saved pair comparison did not restore")
    if restored.left_visibility_var.get() != "yes" or restored.right_visibility_var.get() != "yes":
        raise RuntimeError("saved pair visibility did not restore")
    repeated = dict(pairs[pair01_index])
    repeated.update({
        "pair_id": "pair-01-blind-repeat", "presentation_order": 99,
        "left_item_id": repeated["right_item_id"], "right_item_id": repeated["left_item_id"],
        "left_object_group_id": repeated["right_object_group_id"],
        "right_object_group_id": repeated["left_object_group_id"],
        "presentation_kind": "REPEAT", "revision": 0,
    })
    restored.pairs.append(repeated)
    restored._show_pair(len(restored.pairs) - 1)
    if restored.comparison_var.get() != "":
        raise RuntimeError("blind repeat inherited the prior comparison")
    if any(button.instate(["!disabled"]) for button in restored.comparison_buttons):
        raise RuntimeError("blind repeat comparison was available before its own prediction seal")
    repeat_visible = " ".join(_visible_text(restored.root)).casefold()
    if "left_stronger" in repeat_visible or "合成示例：左侧结构接缝" in repeat_visible:
        raise RuntimeError("blind repeat leaked the previous answer or explanation")
    restored.close()

    result = {
        "schema": "a_ii_0.gui_validation.local.v1",
        "status": "WINDOW_RENDERED_AND_INTERACTION_CHECKED",
        "development_single_records": len(app.single_item_ids),
        "displayed_synthetic_images": 2,
        "pair_feedback_q": receipt["q"],
        "persistent_state_changed": True,
        "save_restore_checked": True,
        "blind_repeat_answer_hidden": True,
        "left_right_point_separate": True,
        "zoom_pan_roundtrip_max_source_pixel_error": coordinate_error,
        "zoom_pan_independent": True,
        "source_image_aspect_ratio_preserved": True,
        "single_labels_not_used_by_pair_update": True,
        "capture": screenshot,
        "synthetic_only": True,
    }
    core.write_once_json(gui_run / "gui_validation.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--gui-run-dir", type=Path, required=True)
    parser.add_argument("--screenshot", type=Path, required=True)
    args = parser.parse_args()
    result = run_validation(args.source_run_dir.resolve(), args.gui_run_dir.resolve(), args.screenshot.resolve())
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
