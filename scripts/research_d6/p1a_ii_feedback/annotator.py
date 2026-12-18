from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk
import tkinter as tk
from typing import Any

import numpy as np
from PIL import Image, ImageOps, ImageTk

import feedback_core as core


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(widget: tk.Text) -> str:
    return widget.get("1.0", "end-1c")


def _set_text(widget: tk.Text, value: str) -> None:
    widget.delete("1.0", "end")
    widget.insert("1.0", value)
    widget.edit_modified(False)


@dataclass
class VisibleItem:
    item_id: str
    object_group_id: str
    image: Image.Image
    image_sha256: str
    role: str


class ImageViewport:
    """Independent image canvas. Coordinates always refer to the displayed source pixels."""

    def __init__(self, parent: ttk.Frame, root: tk.Tk, title: str, image: Image.Image):
        self.root = root
        self.image = ImageOps.exif_transpose(image).convert("RGB")
        self.point_px: tuple[int, int] | None = None
        self.scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.fit_mode = True
        self.point_mode = False
        self.drag_origin: tuple[int, int] | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.frame = ttk.LabelFrame(parent, text=title, padding=4)
        self.frame.rowconfigure(0, weight=1)
        self.frame.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self.frame, background="#202124", highlightthickness=0, width=480, height=560)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        actions = ttk.Frame(self.frame)
        actions.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.fit_button = ttk.Button(actions, text="适合窗口", command=self.fit_image)
        self.fit_button.pack(side="left")
        self.one_button = ttk.Button(actions, text="原图 1:1", command=self.original_size)
        self.one_button.pack(side="left", padx=4)
        self.point_button = ttk.Button(actions, text="设置此侧位置", command=self.toggle_point_mode)
        self.point_button.pack(side="left", padx=4)
        self.clear_button = ttk.Button(actions, text="清除此侧位置", command=self.clear_point)
        self.clear_button.pack(side="left", padx=4)
        self.point_status = ttk.Label(actions, text="未标记")
        self.point_status.pack(side="right", padx=4)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda event: self._zoom_at(event.x, event.y, 1.1))
        self.canvas.bind("<Button-5>", lambda event: self._zoom_at(event.x, event.y, 0.9))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.root.after_idle(self.fit_image)

    @property
    def source_size(self) -> tuple[int, int]:
        return self.image.size

    def grid(self, **kwargs) -> None:
        self.frame.grid(**kwargs)

    def grid_remove(self) -> None:
        self.frame.grid_remove()

    def fit_image(self) -> None:
        self.root.update_idletasks()
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.scale = min(cw / self.image.width, ch / self.image.height)
        self.fit_mode = True
        self.pan_x = (cw - self.image.width * self.scale) / 2.0
        self.pan_y = (ch - self.image.height * self.scale) / 2.0
        self.render()

    def original_size(self) -> None:
        self.root.update_idletasks()
        self.scale = 1.0
        self.fit_mode = False
        self.pan_x = (self.canvas.winfo_width() - self.image.width) / 2.0
        self.pan_y = (self.canvas.winfo_height() - self.image.height) / 2.0
        self.render()

    def render(self) -> None:
        width = max(1, int(round(self.image.width * self.scale)))
        height = max(1, int(round(self.image.height * self.scale)))
        resized = self.image.resize((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized, master=self.root)
        self.canvas.delete("all")
        self.canvas.create_image(self.pan_x, self.pan_y, image=self.photo, anchor="nw", tags="synthetic_image")
        if self.point_px is not None:
            x, y = self.pixel_to_screen(*self.point_px)
            radius = 7
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                    outline="#ffef00", width=2, tags="point_marker")

    def screen_to_pixel(self, x: float, y: float) -> tuple[int, int] | None:
        if self.scale <= 0:
            return None
        ix = int(np.floor((float(x) - self.pan_x) / self.scale))
        iy = int(np.floor((float(y) - self.pan_y) / self.scale))
        if 0 <= ix < self.image.width and 0 <= iy < self.image.height:
            return ix, iy
        return None

    def pixel_to_screen(self, ix: int, iy: int) -> tuple[float, float]:
        return (self.pan_x + (ix + 0.5) * self.scale,
                self.pan_y + (iy + 0.5) * self.scale)

    def _zoom_at(self, x: float, y: float, factor: float) -> None:
        old = self.scale
        new = min(8.0, max(0.05, old * factor))
        if new == old:
            return
        image_x = (x - self.pan_x) / old
        image_y = (y - self.pan_y) / old
        self.scale = new
        self.pan_x = x - image_x * new
        self.pan_y = y - image_y * new
        self.fit_mode = False
        self.render()

    def _wheel(self, event) -> None:
        self._zoom_at(event.x, event.y, 1.1 if event.delta > 0 else 0.9)

    def _on_resize(self, _event=None) -> None:
        if self.fit_mode:
            self.root.after_idle(self.fit_image)

    def _press(self, event) -> None:
        if not self.point_mode:
            self.drag_origin = (event.x, event.y)

    def _move(self, event) -> None:
        if self.drag_origin is None or self.point_mode:
            return
        dx, dy = event.x - self.drag_origin[0], event.y - self.drag_origin[1]
        self.pan_x += dx
        self.pan_y += dy
        self.drag_origin = (event.x, event.y)
        self.fit_mode = False
        self.render()

    def _release(self, event) -> None:
        if self.point_mode:
            pixel = self.screen_to_pixel(event.x, event.y)
            if pixel is not None:
                self.point_px = pixel
                self.point_status.configure(text="已标记")
                self.point_mode = False
                self.point_button.configure(text="设置此侧位置")
                self.render()
        self.drag_origin = None

    def toggle_point_mode(self) -> None:
        self.point_mode = not self.point_mode
        self.point_button.configure(text="点击图像确定位置" if self.point_mode else "设置此侧位置")

    def clear_point(self) -> None:
        self.point_px = None
        self.point_status.configure(text="未标记")
        self.render()


class AnnotationApp:
    """Two ordered phases: independent single-image judgments, then blind pair comparison."""

    def __init__(self, run_dir: Path, items: dict[str, VisibleItem], pairs: list[dict[str, Any]],
                 tokens: dict[str, np.ndarray], masks: dict[str, np.ndarray], *, root: tk.Tk | None = None):
        self.run_dir = Path(run_dir)
        self.items, self.pairs = items, sorted(pairs, key=lambda row: int(row["presentation_order"]))
        self.single_item_ids = sorted(item_id for item_id, item in items.items() if item.role == "development")
        self.tokens, self.masks = tokens, masks
        self.root = root if root is not None else tk.Tk()
        self.root.title("合成属性反馈演示")
        self.root.geometry("1530x900")
        self.root.minsize(1180, 760)
        self.phase = "single"
        self.single_cursor = 0
        self.pair_cursor = 0
        self.current_pair: dict[str, Any] | None = None
        self.pending_revision_reason = ""
        self.started = time.monotonic()
        self.left_view: ImageViewport | None = None
        self.right_view: ImageViewport | None = None
        # Tk variables are created only after the root exists, with explicit master.
        self.progress_var = tk.StringVar(master=self.root, value="")
        self.single_state_var = tk.StringVar(master=self.root, value="")
        self.single_confidence_var = tk.StringVar(master=self.root, value="")
        self.single_point_role_var = tk.StringVar(master=self.root, value="unknown")
        self.left_visibility_var = tk.StringVar(master=self.root, value="")
        self.right_visibility_var = tk.StringVar(master=self.root, value="")
        self.comparison_var = tk.StringVar(master=self.root, value="")
        self.comparison_confidence_var = tk.StringVar(master=self.root, value="")
        self._build_widgets()
        self._show_single(0)

    def _build_widgets(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, padding=(10, 8))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, textvariable=self.progress_var, font=("Segoe UI", 12, "bold")).pack(side="left")
        ttk.Button(header, text="退出并保存进度", command=self.close).pack(side="right")
        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        self.image_area = ttk.Frame(body)
        self.image_area.grid(row=0, column=0, sticky="nsew")
        self.image_area.columnconfigure(0, weight=1)
        self.image_area.columnconfigure(1, weight=1)
        self.image_area.rowconfigure(0, weight=1)
        self.control_area = ttk.Frame(body, padding=(12, 4, 8, 4))
        self.control_area.grid(row=0, column=1, sticky="nsew")
        self.control_area.columnconfigure(0, weight=1)
        self.left_view = ImageViewport(self.image_area, self.root, "图像 A", Image.new("RGB", (320, 240), "white"))
        self.right_view = ImageViewport(self.image_area, self.root, "图像 B", Image.new("RGB", (320, 240), "white"))
        self.left_view.grid(row=0, column=0, sticky="nsew", padx=3)
        self.right_view.grid(row=0, column=1, sticky="nsew", padx=3)
        self._build_single_controls()
        self._build_pair_controls()

    def _build_single_controls(self) -> None:
        self.single_frame = ttk.Frame(self.control_area)
        self.single_frame.grid(row=0, column=0, sticky="nsew")
        self.single_frame.columnconfigure(0, weight=1)
        ttk.Label(self.single_frame, text="第一步：单图独立判断", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(self.single_frame, text="属性：surface_abrasion_visible").grid(row=1, column=0, sticky="w")
        ttk.Label(self.single_frame, text="只判断当前图像可见表面是否存在足够明确的擦伤外观。").grid(row=2, column=0, sticky="w", pady=(4, 5))
        ttk.Label(self.single_frame, text="反光、阴影、规则接缝、纹理或单独裂缝本身不证明擦伤；证据不足可选不确定。").grid(row=3, column=0, sticky="w", pady=(0, 7))
        choices = [
            ("present", "存在可见擦伤"),
            ("absent_assessable", "可评估，未见擦伤"),
            ("unobservable_or_uncertain", "不可观察或不确定"),
            ("not_applicable", "不适用"),
        ]
        for index, (value, label) in enumerate(choices):
            ttk.Radiobutton(self.single_frame, text=label, value=value, variable=self.single_state_var).grid(row=4 + index, column=0, sticky="w", pady=2)
        ttk.Label(self.single_frame, text="判断置信度").grid(row=8, column=0, sticky="w", pady=(8, 2))
        ttk.Combobox(self.single_frame, textvariable=self.single_confidence_var,
                     values=("high", "medium", "low"), state="readonly", width=15).grid(row=9, column=0, sticky="w")
        ttk.Label(self.single_frame, text="位置语义（可选）").grid(row=10, column=0, sticky="w", pady=(8, 2))
        ttk.Combobox(self.single_frame, textvariable=self.single_point_role_var,
                     values=("abrasion_candidate", "confirmed_confusable_region", "other", "unknown"),
                     state="readonly", width=32).grid(row=11, column=0, sticky="w")
        ttk.Label(self.single_frame, text="单图原话备注").grid(row=12, column=0, sticky="w", pady=(8, 2))
        self.single_note = tk.Text(self.single_frame, height=4, wrap="word")
        self.single_note.grid(row=13, column=0, sticky="ew")
        ttk.Label(self.single_frame, text="单图与比较记录分开保存；单图判断不会生成比较答案。", wraplength=370).grid(row=14, column=0, sticky="w", pady=7)
        actions = ttk.Frame(self.single_frame)
        actions.grid(row=15, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(actions, text="保存单图", command=self.save_single).pack(side="left")
        ttk.Button(actions, text="上一张", command=lambda: self._show_single(self.single_cursor - 1)).pack(side="left", padx=5)
        ttk.Button(actions, text="下一张", command=self.next_single).pack(side="left")
        ttk.Button(self.single_frame, text="完成单图后进入双图比较", command=self.enter_pairs).grid(row=16, column=0, sticky="w", pady=(10, 0))

    def _build_pair_controls(self) -> None:
        self.pair_frame = ttk.Frame(self.control_area)
        self.pair_frame.grid(row=0, column=0, sticky="nsew")
        self.pair_frame.columnconfigure(0, weight=1)
        ttk.Label(self.pair_frame, text="第二步：双图比较", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(self.pair_frame, text="纹理中断程度与是否存在擦伤是两个不同问题。", wraplength=390,
                  font=("Segoe UI", 10, "bold")).grid(row=1, column=0, sticky="w", pady=(0, 8))
        ttk.Label(self.pair_frame, text="先选择两侧参考纹理可见性并标记位置，再封存模型预测；比较选项随后开放。").grid(row=2, column=0, sticky="w", pady=(0, 6))
        vis = ttk.Frame(self.pair_frame)
        vis.grid(row=3, column=0, sticky="ew", pady=3)
        ttk.Label(vis, text="A 侧参考纹理").grid(row=0, column=0, sticky="w")
        self.left_visibility_combo = ttk.Combobox(vis, textvariable=self.left_visibility_var, values=("yes", "no", "uncertain"),
                                                  state="readonly", width=12)
        self.left_visibility_combo.grid(row=0, column=1, padx=4)
        ttk.Label(vis, text="B 侧参考纹理").grid(row=1, column=0, sticky="w")
        self.right_visibility_combo = ttk.Combobox(vis, textvariable=self.right_visibility_var, values=("yes", "no", "uncertain"),
                                                   state="readonly", width=12)
        self.right_visibility_combo.grid(row=1, column=1, padx=4)
        self.seal_button = ttk.Button(self.pair_frame, text="封存预测并开放比较", command=self.seal_pair)
        self.seal_button.grid(row=4, column=0, sticky="w", pady=(5, 8))
        ttk.Separator(self.pair_frame).grid(row=5, column=0, sticky="ew", pady=4)
        ttk.Label(self.pair_frame, text="纹理中断强弱").grid(row=6, column=0, sticky="w")
        self.comparison_buttons = []
        for index, (value, label) in enumerate((
            ("left_stronger", "A 侧中断更强"),
            ("right_stronger", "B 侧中断更强"),
            ("similar", "两侧相近"),
            ("unjudgeable", "无法判断"),
        )):
            button = ttk.Radiobutton(self.pair_frame, text=label, value=value, variable=self.comparison_var)
            button.grid(row=7 + index, column=0, sticky="w", pady=2)
            button.state(["disabled"])
            self.comparison_buttons.append(button)
        ttk.Label(self.pair_frame, text="比较置信度").grid(row=11, column=0, sticky="w", pady=(6, 2))
        self.comparison_confidence = ttk.Combobox(self.pair_frame, textvariable=self.comparison_confidence_var,
                                                  values=("high", "medium", "low"), state="disabled", width=14)
        self.comparison_confidence.grid(row=12, column=0, sticky="w")
        ttk.Label(self.pair_frame, text="比较原话说明（按原文保存，不参与学习）").grid(row=13, column=0, sticky="w", pady=(6, 2))
        self.explanation = tk.Text(self.pair_frame, height=4, wrap="word")
        self.explanation.grid(row=14, column=0, sticky="ew")
        self.save_pair_button = ttk.Button(self.pair_frame, text="保存比较反馈", command=self.save_pair_feedback)
        self.save_pair_button.grid(row=15, column=0, sticky="w", pady=(7, 0))
        self.revise_pair_button = ttk.Button(self.pair_frame, text="为最后一对创建修订版本",
                                             command=self.begin_pair_revision)
        self.revise_pair_button.grid(row=16, column=0, sticky="w", pady=(4, 0))
        actions = ttk.Frame(self.pair_frame)
        actions.grid(row=17, column=0, sticky="ew", pady=(7, 0))
        ttk.Button(actions, text="上一对", command=lambda: self._show_pair(self.pair_cursor - 1)).pack(side="left")
        ttk.Button(actions, text="下一对", command=lambda: self._show_pair(self.pair_cursor + 1)).pack(side="left", padx=6)

    def _single_files(self, item_id: str) -> list[Path]:
        return sorted((self.run_dir / "single_annotations").glob(f"single-{item_id}_r*.json"))

    def _latest_single(self, item_id: str) -> dict[str, Any] | None:
        paths = self._single_files(item_id)
        return core.read_json(paths[-1]) if paths else None

    def _show_single(self, index: int) -> None:
        if not 0 <= index < len(self.single_item_ids):
            return
        self.phase, self.single_cursor = "single", index
        self.pair_frame.grid_remove()
        self.single_frame.grid()
        self.right_view.grid_remove()
        item_id = self.single_item_ids[index]
        item = self.items[item_id]
        self.left_view.image = item.image
        self.left_view.point_px = None
        self.left_view.point_status.configure(text="未标记")
        self.left_view.fit_mode = True
        self.left_view.root.after_idle(self.left_view.fit_image)
        existing = self._latest_single(item_id)
        self.single_state_var.set(existing.get("attribute_state", "") if existing else "")
        self.single_confidence_var.set(existing.get("confidence", "") if existing else "")
        self.single_point_role_var.set(existing.get("point_role", "unknown") if existing else "unknown")
        self.left_view.point_px = tuple(existing["point_xy_px"]) if existing and existing.get("point_xy_px") else None
        self.left_view.point_status.configure(text="已标记" if self.left_view.point_px else "未标记")
        _set_text(self.single_note, existing.get("raw_note", "") if existing else "")
        self.progress_var.set(f"单图独立判断  {index + 1}/{len(self.single_item_ids)}")
        self.started = time.monotonic()

    def _point(self, item: VisibleItem, view: ImageViewport) -> dict[str, Any] | None:
        if view.point_px is None:
            return None
        geometry = core.canonical_geometry(*item.image.size)
        return core.point_record(*view.point_px, geometry)

    def save_single(self, revision_reason: str | None = None) -> bool:
        item = self.items[self.single_item_ids[self.single_cursor]]
        state = self.single_state_var.get()
        confidence = self.single_confidence_var.get()
        if state not in core.VALID_SINGLE_STATES or confidence not in {"high", "medium", "low"}:
            messagebox.showinfo("需要完整标注", "请选择四态属性判断和置信度。", parent=self.root)
            return False
        latest = self._latest_single(item.item_id)
        point = self._point(item, self.left_view)
        revision = 0 if latest is None else int(latest["revision"])
        if latest is not None:
            current = {
                "attribute_state": state, "confidence": confidence, "point_role": self.single_point_role_var.get(),
                "point_xy_px": list(self.left_view.point_px) if self.left_view.point_px else None,
                "raw_note": _text(self.single_note),
            }
            old = {key: latest.get(key) for key in current}
            if current == old:
                return True
            if revision_reason is None:
                revision_reason = simpledialog.askstring("新建修订版本", "请写明修订原因；原记录会保留。", parent=self.root)
            if not revision_reason:
                return False
            revision += 1
        record = {
            "schema": "a_ii_0.single_annotation.v1", "presentation_id": f"single-{item.item_id}",
            "item_id": item.item_id, "object_group_id": item.object_group_id,
            "image_sha256": item.image_sha256, "attribute_id": "surface_abrasion_visible",
            "attribute_state": state, "confidence": confidence,
            "point_xy_px": list(self.left_view.point_px) if self.left_view.point_px else None,
            "point": point, "point_role": self.single_point_role_var.get(),
            "raw_note": _text(self.single_note), "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "revision": revision, "revision_reason": revision_reason or "",
            "created_utc": _utc_now(), "synthetic_only": True,
        }
        path = self.run_dir / "single_annotations" / f"single-{item.item_id}_r{revision:02d}.json"
        core.write_once_json(path, record)
        self.started = time.monotonic()
        return True

    def next_single(self) -> None:
        if self.save_single() and self.single_cursor + 1 < len(self.single_item_ids):
            self._show_single(self.single_cursor + 1)

    def enter_pairs(self) -> None:
        missing = [item_id for item_id in self.single_item_ids if self._latest_single(item_id) is None]
        if missing:
            messagebox.showinfo("单图步骤未完成", "请先完成所有合成演示单图记录；单图答案不会自动填充比较。", parent=self.root)
            return
        self._show_pair(0)

    def _pair_stem(self, pair: dict[str, Any]) -> str:
        return f"{pair['pair_id']}_r{int(pair.get('revision', 0)):02d}"

    def _read_pair_input(self, pair: dict[str, Any]) -> dict[str, Any] | None:
        pattern = f"{pair['pair_id']}_r*.json"
        paths = sorted((self.run_dir / "pair_inputs").glob(pattern))
        if not paths:
            return None
        return core.read_json(paths[-1])

    def _read_pair_feedback(self, pair: dict[str, Any]) -> dict[str, Any] | None:
        paths = sorted((self.run_dir / "feedback").glob(f"{pair['pair_id']}_r*.json"))
        if not paths:
            return None
        return core.read_json(paths[-1])

    def _show_pair(self, index: int) -> None:
        if not 0 <= index < len(self.pairs):
            return
        if self.phase == "pair":
            self._save_pair_draft()
        self.phase, self.pair_cursor = "pair", index
        self.single_frame.grid_remove()
        self.pair_frame.grid()
        self.right_view.grid()
        pair = dict(self.pairs[index])
        stored = self._read_pair_input(pair)
        if stored:
            pair["revision"] = int(stored.get("revision", 0))
        self.current_pair = pair
        self.pending_revision_reason = ""
        self.save_pair_button.configure(text="保存比较反馈")
        for widget in (self.left_view.point_button, self.left_view.clear_button,
                       self.right_view.point_button, self.right_view.clear_button):
            widget.state(["!disabled"])
        self.left_visibility_combo.state(["!disabled"])
        self.right_visibility_combo.state(["!disabled"])
        left, right = self.items[pair["left_item_id"]], self.items[pair["right_item_id"]]
        self.left_view.image, self.right_view.image = left.image, right.image
        self.left_view.point_px = self.right_view.point_px = None
        self.left_view.point_status.configure(text="未标记")
        self.right_view.point_status.configure(text="未标记")
        self.left_view.fit_mode = self.right_view.fit_mode = True
        self.left_view.root.after_idle(self.left_view.fit_image)
        self.right_view.root.after_idle(self.right_view.fit_image)
        if stored:
            self.left_visibility_var.set(stored["left_reference_texture_visible"])
            self.right_visibility_var.set(stored["right_reference_texture_visible"])
            self.left_view.point_px = tuple(stored["left_point_xy_px"]) if stored.get("left_point_xy_px") else None
            self.right_view.point_px = tuple(stored["right_point_xy_px"]) if stored.get("right_point_xy_px") else None
            self.left_view.point_status.configure(text="已标记" if self.left_view.point_px else "未标记")
            self.right_view.point_status.configure(text="已标记" if self.right_view.point_px else "未标记")
        else:
            draft_path = self.run_dir / "pair_drafts" / f"{pair['pair_id']}.json"
            draft = core.read_json(draft_path) if draft_path.exists() else {}
            self.left_visibility_var.set(draft.get("left_reference_texture_visible", ""))
            self.right_visibility_var.set(draft.get("right_reference_texture_visible", ""))
            self.left_view.point_px = tuple(draft["left_point_xy_px"]) if draft.get("left_point_xy_px") else None
            self.right_view.point_px = tuple(draft["right_point_xy_px"]) if draft.get("right_point_xy_px") else None
            self.left_view.point_status.configure(text="已标记" if self.left_view.point_px else "未标记")
            self.right_view.point_status.configure(text="已标记" if self.right_view.point_px else "未标记")
        self.comparison_var.set("")
        self.comparison_confidence_var.set("")
        _set_text(self.explanation, "")
        saved = self._read_pair_feedback(pair)
        seal_path = self.run_dir / "predictions" / f"{self._pair_stem(pair)}.json"
        sealed = seal_path.exists()
        for button in self.comparison_buttons:
            button.state(["!disabled"] if sealed and not saved else ["disabled"])
        self.comparison_confidence.state(["!disabled"] if sealed and not saved else ["disabled"])
        self.save_pair_button.state(["!disabled"] if sealed and not saved else ["disabled"])
        self.revise_pair_button.state(["!disabled"] if saved else ["disabled"])
        self.seal_button.state(["disabled"] if sealed else ["!disabled"])
        if saved:
            self.comparison_var.set(saved["comparison"])
            self.comparison_confidence_var.set(saved["confidence"])
            feedback_record = core.read_json(self.run_dir / "feedback" / f"{self._pair_stem(pair)}.json")
            _set_text(self.explanation, feedback_record.get("explanation_raw", ""))
        self.progress_var.set(f"双图比较  {index + 1}/{len(self.pairs)}")
        self.started = time.monotonic()

    def _pair_input_value(self, pair: dict[str, Any]) -> dict[str, Any]:
        left, right = self.items[pair["left_item_id"]], self.items[pair["right_item_id"]]
        if self.left_visibility_var.get() not in core.VISIBILITY or self.right_visibility_var.get() not in core.VISIBILITY:
            raise ValueError("请分别选择 A、B 两侧参考纹理的可见性。")
        return {
            "schema": "a_ii_0.pair_input.v1", "pair_id": pair["pair_id"], "revision": int(pair.get("revision", 0)),
            "presentation_order": int(pair["presentation_order"]), "presentation_kind": pair.get("presentation_kind", "FIRST"),
            "left_item_id": left.item_id, "right_item_id": right.item_id,
            "left_object_group_id": left.object_group_id, "right_object_group_id": right.object_group_id,
            "left_image_sha256": left.image_sha256, "right_image_sha256": right.image_sha256,
            "left_source_width": left.image.width, "left_source_height": left.image.height,
            "right_source_width": right.image.width, "right_source_height": right.image.height,
            "left_point_xy_px": list(self.left_view.point_px) if self.left_view.point_px else None,
            "right_point_xy_px": list(self.right_view.point_px) if self.right_view.point_px else None,
            "left_point": self._point(left, self.left_view), "right_point": self._point(right, self.right_view),
            "left_reference_texture_visible": self.left_visibility_var.get(),
            "right_reference_texture_visible": self.right_visibility_var.get(),
            "cue_id": core.CUE_ID, "elapsed_seconds_before_seal": round(time.monotonic() - self.started, 3),
        }

    def _relation(self, item: VisibleItem, point: dict[str, Any] | None) -> tuple[np.ndarray | None, bool]:
        if point is None:
            return None, False
        z, info = core.relation_from_tokens(self.tokens[item.item_id], point, self.masks[item.item_id])
        return z, bool(info["valid"])

    def seal_pair(self) -> bool:
        pair = self.pairs[self.pair_cursor]
        try:
            pair_input = self._pair_input_value(pair)
            left, right = self.items[pair["left_item_id"]], self.items[pair["right_item_id"]]
            z_left, valid_left = self._relation(left, pair_input["left_point"])
            z_right, valid_right = self._relation(right, pair_input["right_point"])
            core.seal_prediction(self.run_dir, pair_input, z_left, z_right, valid_left, valid_right)
        except (ValueError, FileExistsError, RuntimeError) as exc:
            messagebox.showerror("封存失败", str(exc), parent=self.root)
            return False
        for button in self.comparison_buttons:
            button.state(["!disabled"])
        self.comparison_confidence.state(["!disabled"])
        self.save_pair_button.state(["!disabled"])
        self.seal_button.state(["disabled"])
        return True

    def save_pair_feedback(self) -> bool:
        pair = self.current_pair or dict(self.pairs[self.pair_cursor])
        comparison = self.comparison_var.get()
        confidence = self.comparison_confidence_var.get()
        if comparison not in {*core.COMPARISON_Q, "unjudgeable"} or confidence not in {"high", "medium", "low"}:
            messagebox.showinfo("需要完成比较", "请选择强弱比较及置信度。", parent=self.root)
            return False
        pair_input = self._read_pair_input(pair)
        if not pair_input:
            messagebox.showerror("缺少封存输入", "先封存预测，再提供比较反馈。", parent=self.root)
            return False
        explanation = _text(self.explanation)
        try:
            if self.pending_revision_reason:
                receipt, pointer = core.revise_tail_feedback(
                    self.run_dir, pair_input, comparison, confidence, explanation,
                    self.pending_revision_reason,
                )
                pair["revision"] = int(pair.get("revision", 0)) + 1
                self.current_pair = pair
            else:
                receipt, pointer = core.save_feedback(self.run_dir, pair_input, comparison, confidence, explanation)
            final = {
                "schema": "a_ii_0.pair_annotation.v1", **pair_input,
                "comparison": comparison, "comparison_confidence": confidence,
                "explanation_raw": explanation, "elapsed_seconds": round(time.monotonic() - self.started, 3),
                "revision": int(pair.get("revision", 0)),
                "revision_reason": self.pending_revision_reason,
                "feedback_receipt_sha256": core.sha256_file(self.run_dir / "feedback" / f"{self._pair_stem(pair)}.json"),
                "updated_model_state_digest": pointer["state_digest"],
                "feedback_cost_status": "synthetic_gui_entry; not a real paid annotation",
                "synthetic_only": True,
            }
            core.write_once_json(self.run_dir / "pair_annotations" / f"{self._pair_stem(pair)}.json", final)
        except (ValueError, FileExistsError, RuntimeError) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)
            return False
        for button in self.comparison_buttons:
            button.state(["disabled"])
        self.comparison_confidence.state(["disabled"])
        self.save_pair_button.state(["disabled"])
        self.revise_pair_button.state(["!disabled"])
        self.pending_revision_reason = ""
        return True

    def begin_pair_revision(self) -> None:
        pair = self.current_pair or dict(self.pairs[self.pair_cursor])
        saved = self._read_pair_feedback(pair)
        if not saved:
            return
        later = []
        for path in (self.run_dir / "feedback").glob("*.json"):
            row = core.read_json(path)
            if row["pair_id"] != pair["pair_id"] and int(row["event_index"]) > int(saved["event_index"]):
                later.append(row)
        if later:
            messagebox.showinfo(
                "需要从历史前缀重建",
                "该比较之后已有反馈事件。为防止沿用受旧答案影响的后续预测，请从合法事件前缀启动新版本回放。",
                parent=self.root,
            )
            return
        reason = simpledialog.askstring("比较修订", "请写明本次修订原因；旧版本会保留。", parent=self.root)
        if not reason or not reason.strip():
            return
        self.pending_revision_reason = reason.strip()
        self.comparison_var.set(saved["comparison"])
        self.comparison_confidence_var.set(saved["confidence"])
        for button in self.comparison_buttons:
            button.state(["!disabled"])
        self.comparison_confidence.state(["!disabled"])
        self.save_pair_button.configure(text="保存为新修订版本")
        self.save_pair_button.state(["!disabled"])
        self.revise_pair_button.state(["disabled"])
        self.left_view.point_button.state(["disabled"])
        self.left_view.clear_button.state(["disabled"])
        self.right_view.point_button.state(["disabled"])
        self.right_view.clear_button.state(["disabled"])
        self.left_visibility_combo.state(["disabled"])
        self.right_visibility_combo.state(["disabled"])

    def _save_pair_draft(self) -> None:
        if self.phase != "pair" or self.pair_cursor >= len(self.pairs):
            return
        pair = self.pairs[self.pair_cursor]
        if (self.run_dir / "pair_inputs" / f"{self._pair_stem(pair)}.json").exists():
            return
        value = {
            "left_reference_texture_visible": self.left_visibility_var.get(),
            "right_reference_texture_visible": self.right_visibility_var.get(),
            "left_point_xy_px": list(self.left_view.point_px) if self.left_view.point_px else None,
            "right_point_xy_px": list(self.right_view.point_px) if self.right_view.point_px else None,
            "saved_utc": _utc_now(), "draft_version": 1,
        }
        core.atomic_json(self.run_dir / "pair_drafts" / f"{pair['pair_id']}.json", value)

    def close(self) -> None:
        if self.phase == "pair":
            self._save_pair_draft()
        self.root.destroy()


def load_visible_fixture(input_manifest_path: Path) -> tuple[dict[str, VisibleItem], list[dict[str, Any]]]:
    manifest = core.read_json(input_manifest_path)
    items: dict[str, VisibleItem] = {}
    for row in manifest["items"]:
        image_path = Path(row["synthetic_path"])
        if core.sha256_file(image_path) != row["image_sha256"]:
            raise ValueError("synthetic image hash changed")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").copy()
        items[row["item_id"]] = VisibleItem(row["item_id"], row["object_group_id"], image,
                                            row["image_sha256"], row["feature_role"])
    pairs = [row for row in manifest["pairs"] if row["study_role"] == "development"]
    return items, pairs


def launch_app(run_dir: Path, items: dict[str, VisibleItem], pairs: list[dict[str, Any]],
               tokens: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> None:
    root = tk.Tk()
    app = AnnotationApp(run_dir, items, pairs, tokens, masks, root=root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()
