"""
Mahjong Soul CV Detector - GUI Application
Real-time game window monitoring with YOLO tile detection.
Supports arbitrary quadrilateral regions with perspective correction.
Designed for future integration with an AI decision agent.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageGrab, ImageDraw, ImageFont
import cv2
import numpy as np
import ctypes
from ctypes import windll, wintypes
import threading
import time
import json
import os

import mahjong_regions
import config
from detect_board import MahjongDetector
from status_model import load_status_model, predict as status_predict

# ============================================================
# Windows Capture Helpers
# ============================================================
user32 = windll.user32

try:
    windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def enum_windows():
    results = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value:
                    results.append((hwnd, buf.value))
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return results


def capture_window(hwnd):
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    bbox = (rect.left, rect.top, rect.right, rect.bottom)
    try:
        return ImageGrab.grab(bbox=bbox, all_screens=True)
    except Exception as e:
        print(f"[capture] Failed: {e}")
        return None


def capture_fullscreen():
    try:
        return ImageGrab.grab(all_screens=True)
    except Exception as e:
        print(f"[capture] Failed: {e}")
        return None


# ============================================================
# Geometry helpers
# ============================================================
def point_in_quad(px, py, quad):
    """Check if point (px,py) is inside a convex quadrilateral (4 points)."""
    # Use cross-product sign test for convex polygon
    n = len(quad)
    for i in range(n):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % n]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if cross < 0:
            return False
    return True


def quad_area(quad):
    """Shoelace area of a quadrilateral."""
    n = len(quad)
    area = 0
    for i in range(n):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


# ============================================================
# Main Application
# ============================================================
class MahjongGUI(tk.Tk):
    CORNER_NAMES = ["TL", "TR", "BR", "BL"]  # the 4 corners in order

    def __init__(self):
        super().__init__()
        self.title("Mahjong Soul CV Detector")
        self.geometry("1920x960")
        self.minsize(1200, 600)

        # --- State ---
        # regions: {name: [[x,y],[x,y],[x,y],[x,y]]}  (TL, TR, BR, BL)
        self.regions = {k: [list(p) for p in v]
                        for k, v in mahjong_regions.REGIONS.items()}
        self.current_pil = None
        self.current_cv = None
        self.tk_bg_image = None

        # display transform
        self.scale = 1.0
        self.off_x = 0
        self.off_y = 0

        # interaction
        self.sel_key = None           # selected region name
        self.drag_corner = None       # index 0-3 if dragging a corner, or 'move'
        self.drag_start_img = None
        self.drag_orig_pts = None
        self.hover_corner = None      # index 0-3 or None

        # auto-refresh
        self._auto_job = None

        # source
        self.source_var = tk.StringVar(value="Window")
        self.window_map = {}
        self.sel_hwnd = None

        # detector (YOLO)
        self.detector = None
        # status model (Faster R-CNN multi-task)
        self.status_model = None
        self.status_device = None
        self.status_result = None  # latest status prediction
        threading.Thread(target=self._load_detector, daemon=True).start()
        threading.Thread(target=self._load_status_model, daemon=True).start()

        self.game_state = {}
        self._result_images = []

        self._build_ui()

    def _load_detector(self):
        print("[detector] Loading YOLO model ...")
        self.detector = MahjongDetector()
        print("[detector] YOLO Ready.")

    def _load_status_model(self):
        try:
            print("[status] Loading status model ...")
            self.status_model, self.status_device = load_status_model()
            print("[status] Ready.")
        except FileNotFoundError as e:
            print(f"[status] {e}")
            print("[status] Status model not available - status detection disabled.")

    # ----------------------------------------------------------
    # UI
    # ----------------------------------------------------------
    def _build_ui(self):
        # ---- toolbar ----
        tb = ttk.Frame(self, padding=4)
        tb.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(tb, text="Source:").pack(side=tk.LEFT, padx=(0, 4))
        src_cb = ttk.Combobox(tb, textvariable=self.source_var,
                              values=["File", "Screen", "Window"],
                              state="readonly", width=8)
        src_cb.pack(side=tk.LEFT)
        src_cb.bind("<<ComboboxSelected>>", self._on_source_change)

        self.win_cb = ttk.Combobox(tb, state="readonly", width=40)
        self.win_cb.pack(side=tk.LEFT, padx=4)
        self.win_cb.bind("<<ComboboxSelected>>", self._on_win_pick)

        ttk.Button(tb, text="Refresh", command=self._refresh_win_list).pack(side=tk.LEFT)
        ttk.Button(tb, text="Capture", command=self._do_capture).pack(side=tk.LEFT, padx=6)
        ttk.Button(tb, text="Detect", command=self._do_detect).pack(side=tk.LEFT)

        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self.auto_var = tk.BooleanVar(value=False)
        self.hz_var = tk.DoubleVar(value=1.0)
        ttk.Checkbutton(tb, text="Auto", variable=self.auto_var,
                        command=self._toggle_auto).pack(side=tk.LEFT)
        ttk.Label(tb, text="Hz:").pack(side=tk.LEFT, padx=(4, 0))
        ttk.Entry(tb, textvariable=self.hz_var, width=4).pack(side=tk.LEFT)

        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Button(tb, text="Save Regions", command=self._save_regions).pack(side=tk.LEFT)

        # ---- status bar (game status from status model) ----
        status_bar = ttk.Frame(self, padding=2)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.lbl_game_status = ttk.Label(status_bar, text="游戏状态: -",
                                          font=("Consolas", 11))
        self.lbl_game_status.pack(side=tk.LEFT, padx=10)

        self.lbl_actions = ttk.Label(status_bar, text="操作按钮: -",
                                      font=("Consolas", 11))
        self.lbl_actions.pack(side=tk.LEFT, padx=10)

        # ---- main split: 3-column layout ----
        pw = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pw.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # LEFT: canvas
        left = ttk.Frame(pw)
        pw.add(left, weight=3)
        self.canvas = tk.Canvas(left, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self._redisplay())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_hover)

        # MIDDLE: region editing controls
        mid = ttk.Frame(pw, width=220)
        pw.add(mid, weight=0)

        # Region list
        ttk.Label(mid, text="Regions (click canvas or list)").pack(anchor=tk.W)
        self.reg_lb = tk.Listbox(mid, height=10, exportselection=False,
                                 font=("Consolas", 9))
        self.reg_lb.pack(fill=tk.X, padx=4, pady=2)
        self.reg_lb.bind("<<ListboxSelect>>", self._on_lb_select)
        for k in self.regions:
            self.reg_lb.insert(tk.END, k)

        # Coordinate editor: 4 corners x 2 coords = 8 entries
        ttk.Label(mid, text="Quad corners (TL TR BR BL):").pack(anchor=tk.W, padx=4)
        coord_grid = ttk.Frame(mid)
        coord_grid.pack(fill=tk.X, padx=4, pady=2)

        self.coord_vars = []  # [(var_x, var_y), ...] for 4 corners
        for i, label in enumerate(self.CORNER_NAMES):
            row = ttk.Frame(coord_grid)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{label}:", width=3).pack(side=tk.LEFT)
            vx = tk.IntVar()
            vy = tk.IntVar()
            ttk.Entry(row, textvariable=vx, width=5).pack(side=tk.LEFT, padx=2)
            ttk.Entry(row, textvariable=vy, width=5).pack(side=tk.LEFT, padx=2)
            self.coord_vars.append((vx, vy))

        # Aspect ratio editor
        ratio_frame = ttk.Frame(mid)
        ratio_frame.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(ratio_frame, text="Aspect Ratio (W/H):").pack(side=tk.LEFT)
        self.ratio_var = tk.DoubleVar(value=0.0)
        ratio_entry = ttk.Entry(ratio_frame, textvariable=self.ratio_var, width=8)
        ratio_entry.pack(side=tk.LEFT, padx=4)
        ttk.Label(ratio_frame, text="(0=auto)", font=("Arial", 8)).pack(side=tk.LEFT)

        ttk.Button(mid, text="Apply Coords", command=self._apply_coords).pack(pady=2)

        # RIGHT: Detection results (full-height column)
        right = ttk.Frame(pw, width=400)
        pw.add(right, weight=1)

        ttk.Label(right, text="Detection Results",
                  font=("Arial", 10, "bold")).pack(anchor=tk.W, padx=4, pady=(2, 4))

        res_outer = ttk.Frame(right)
        res_outer.pack(fill=tk.BOTH, expand=True)
        self.res_canvas = tk.Canvas(res_outer, highlightthickness=0, width=380)
        res_sb = ttk.Scrollbar(res_outer, orient=tk.VERTICAL,
                               command=self.res_canvas.yview)
        self.res_frame = ttk.Frame(self.res_canvas)
        self.res_frame.bind("<Configure>",
                            lambda e: self.res_canvas.configure(
                                scrollregion=self.res_canvas.bbox("all")))
        self.res_canvas.create_window((0, 0), window=self.res_frame, anchor="nw")
        self.res_canvas.configure(yscrollcommand=res_sb.set)
        self.res_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        res_sb.pack(side=tk.RIGHT, fill=tk.Y)

        # Enable mouse wheel scrolling on results
        def _on_mousewheel(event):
            self.res_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self.res_canvas.bind("<MouseWheel>", _on_mousewheel)
        self.res_frame.bind("<MouseWheel>", _on_mousewheel)

        self._refresh_win_list()

    # ----------------------------------------------------------
    # Source & Capture
    # ----------------------------------------------------------
    def _on_source_change(self, _=None):
        if self.source_var.get() == "Window":
            self._refresh_win_list()

    def _refresh_win_list(self):
        wins = enum_windows()
        self.window_map = {}
        for hwnd, title in wins:
            key = title if title not in self.window_map else f"{title} #{hwnd}"
            self.window_map[key] = hwnd
        self.win_cb["values"] = list(self.window_map.keys())
        if self.window_map:
            self.win_cb.current(0)
            self._on_win_pick()

    def _on_win_pick(self, _=None):
        self.sel_hwnd = self.window_map.get(self.win_cb.get())

    def _do_capture(self):
        mode = self.source_var.get()
        img = None
        if mode == "File":
            path = filedialog.askopenfilename(
                filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp")])
            if path:
                img = Image.open(path)
        elif mode == "Screen":
            img = capture_fullscreen()
        elif mode == "Window" and self.sel_hwnd:
            img = capture_window(self.sel_hwnd)

        if img is not None:
            self.current_pil = img.convert("RGB")
            self.current_cv = cv2.cvtColor(np.array(self.current_pil),
                                           cv2.COLOR_RGB2BGR)
            self._redisplay()

    # ----------------------------------------------------------
    # Canvas Display
    # ----------------------------------------------------------
    def _redisplay(self):
        if self.current_pil is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        iw, ih = self.current_pil.size
        self.scale = min(cw / iw, ch / ih)
        nw, nh = int(iw * self.scale), int(ih * self.scale)
        self.off_x = (cw - nw) // 2
        self.off_y = (ch - nh) // 2

        resized = self.current_pil.resize((nw, nh), Image.Resampling.LANCZOS)
        self.tk_bg_image = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(self.off_x, self.off_y,
                                 image=self.tk_bg_image, anchor=tk.NW)
        self._draw_regions()

    def _i2c(self, x, y):
        return x * self.scale + self.off_x, y * self.scale + self.off_y

    def _c2i(self, cx, cy):
        if self.scale == 0:
            return 0, 0
        return (cx - self.off_x) / self.scale, (cy - self.off_y) / self.scale

    # ----------------------------------------------------------
    # Region Drawing (quads)
    # ----------------------------------------------------------
    def _draw_regions(self):
        self.canvas.delete("rgn")
        for name, pts in self.regions.items():
            sel = name == self.sel_key
            color = "#ff4444" if sel else "#44ddff"
            w = 2 if sel else 1

            # Convert 4 image-space points to canvas-space
            cpts = [self._i2c(p[0], p[1]) for p in pts]

            # Draw quad outline (polygon)
            flat = []
            for cx, cy in cpts:
                flat.extend([cx, cy])
            self.canvas.create_polygon(*flat, outline=color, fill="",
                                       width=w, tags="rgn")

            # Label
            self.canvas.create_text(cpts[0][0] + 2, cpts[0][1] - 2,
                                    text=name, anchor=tk.SW, fill=color,
                                    font=("Arial", 8), tags="rgn")

            # Corner handles when selected
            if sel:
                for i, (cx, cy) in enumerate(cpts):
                    self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5,
                                            fill="yellow", outline="black",
                                            tags=("rgn", f"corner_{i}"))
                    # Show corner label
                    self.canvas.create_text(cx + 8, cy - 8,
                                            text=self.CORNER_NAMES[i],
                                            fill="yellow",
                                            font=("Arial", 7), tags="rgn")

    # ----------------------------------------------------------
    # Mouse Interaction
    # ----------------------------------------------------------
    def _hit_corner(self, cx, cy):
        """Check if cursor is near a corner handle of the selected region.
        Returns corner index (0-3) or None."""
        if not self.sel_key:
            return None
        pts = self.regions[self.sel_key]
        for i, p in enumerate(pts):
            hx, hy = self._i2c(p[0], p[1])
            if abs(cx - hx) <= 7 and abs(cy - hy) <= 7:
                return i
        return None

    def _on_hover(self, event):
        h = self._hit_corner(event.x, event.y)
        self.hover_corner = h
        if h is not None:
            self.canvas.config(cursor="fleur")  # move cursor for corner
        else:
            self.canvas.config(cursor="cross")

    def _on_press(self, event):
        ix, iy = self._c2i(event.x, event.y)

        # 1) Corner drag?
        if self.hover_corner is not None and self.sel_key:
            self.drag_corner = self.hover_corner
            self.drag_start_img = (ix, iy)
            self.drag_orig_pts = [list(p) for p in self.regions[self.sel_key]]
            return

        # 2) Hit-test regions (prefer smallest area)
        best, best_area = None, float("inf")
        for name, pts in self.regions.items():
            if point_in_quad(ix, iy, pts):
                a = quad_area(pts)
                if a < best_area:
                    best, best_area = name, a

        if best:
            self._select(best)
            self.drag_corner = "move"
            self.drag_start_img = (ix, iy)
            self.drag_orig_pts = [list(p) for p in self.regions[best]]
        else:
            self._select(None)

    def _on_drag(self, event):
        if self.drag_corner is None or not self.sel_key:
            return
        ix, iy = self._c2i(event.x, event.y)
        dx = ix - self.drag_start_img[0]
        dy = iy - self.drag_start_img[1]

        if self.drag_corner == "move":
            # Move entire quad
            new_pts = [[int(p[0] + dx), int(p[1] + dy)]
                       for p in self.drag_orig_pts]
        else:
            # Move single corner
            new_pts = [list(p) for p in self.drag_orig_pts]
            ci = self.drag_corner
            new_pts[ci] = [int(self.drag_orig_pts[ci][0] + dx),
                           int(self.drag_orig_pts[ci][1] + dy)]

        self.regions[self.sel_key] = new_pts
        self._sync_coord_vars()
        self._draw_regions()

    def _on_release(self, _):
        self.drag_corner = None

    # ----------------------------------------------------------
    # Selection
    # ----------------------------------------------------------
    def _select(self, key):
        self.sel_key = key
        self.reg_lb.selection_clear(0, tk.END)
        if key:
            keys = list(self.regions.keys())
            if key in keys:
                idx = keys.index(key)
                self.reg_lb.selection_set(idx)
                self.reg_lb.see(idx)
            self._sync_coord_vars()
            # Sync aspect ratio
            ratio = mahjong_regions.REGION_ASPECT_RATIOS.get(key, 0.0)
            self.ratio_var.set(ratio if ratio else 0.0)
        self._draw_regions()

    def _on_lb_select(self, _):
        sel = self.reg_lb.curselection()
        if sel:
            self._select(self.reg_lb.get(sel[0]))

    def _sync_coord_vars(self):
        if self.sel_key and self.sel_key in self.regions:
            pts = self.regions[self.sel_key]
            for i in range(4):
                self.coord_vars[i][0].set(int(pts[i][0]))
                self.coord_vars[i][1].set(int(pts[i][1]))

    def _apply_coords(self):
        if not self.sel_key:
            return
        try:
            pts = []
            for vx, vy in self.coord_vars:
                pts.append([vx.get(), vy.get()])
            self.regions[self.sel_key] = pts
            
            # Update aspect ratio
            ratio = self.ratio_var.get()
            mahjong_regions.REGION_ASPECT_RATIOS[self.sel_key] = ratio if ratio > 0 else 0.0
        except tk.TclError:
            return
        self._draw_regions()

    def _save_regions(self):
        try:
            mahjong_regions.save_overrides(self.regions, mahjong_regions.REGION_ASPECT_RATIOS)
            messagebox.showinfo("OK", "Regions saved to regions_config.json")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ----------------------------------------------------------
    # Auto Refresh
    # ----------------------------------------------------------
    def _toggle_auto(self):
        if self.auto_var.get():
            self._auto_tick()
        else:
            if self._auto_job:
                self.after_cancel(self._auto_job)
                self._auto_job = None

    def _auto_tick(self):
        if not self.auto_var.get():
            self._auto_job = None
            return

        t0 = time.perf_counter()

        mode = self.source_var.get()
        if mode == "Window" and self.sel_hwnd:
            img = capture_window(self.sel_hwnd)
            if img:
                self.current_pil = img.convert("RGB")
                self.current_cv = cv2.cvtColor(np.array(self.current_pil),
                                               cv2.COLOR_RGB2BGR)
                self._redisplay()
        elif mode == "Screen":
            img = capture_fullscreen()
            if img:
                self.current_pil = img.convert("RGB")
                self.current_cv = cv2.cvtColor(np.array(self.current_pil),
                                               cv2.COLOR_RGB2BGR)
                self._redisplay()

        self._do_detect()

        elapsed_ms = (time.perf_counter() - t0) * 1000
        try:
            hz = max(self.hz_var.get(), 0.1)
        except tk.TclError:
            hz = 1.0
        interval = max(1, int(1000 / hz - elapsed_ms))
        self._auto_job = self.after(interval, self._auto_tick)

    # ----------------------------------------------------------
    # Detection (with perspective warp)
    # ----------------------------------------------------------
    def _do_detect(self):
        if self.detector is None or self.current_cv is None:
            return

        img = self.current_cv
        state = {}
        self._result_images.clear()

        for child in self.res_frame.winfo_children():
            child.destroy()

        for name, pts in self.regions.items():
            # Perspective warp the quad to a rectangle with aspect ratio correction
            target_ar = mahjong_regions.REGION_ASPECT_RATIOS.get(name, 0.0)
            crop = mahjong_regions.warp_quad(img, pts, target_ratio=target_ar if target_ar > 0 else None)
            
            if crop is None or crop.size == 0:
                state[name] = []
                continue

            # Rotate if needed
            rot = mahjong_regions.REGION_ROTATION.get(name)
            if rot is not None:
                crop = cv2.rotate(crop, rot)

            # YOLO inference
            results = self.detector.model(crop, verbose=False)

            # Parse detections
            dets = []
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                label = self.detector.class_names[cls_id]
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                dets.append({
                    "card": label,
                    "conf": box.conf[0].item(),
                    "cx": (bx1 + bx2) / 2,
                    "cy": (by1 + by2) / 2,
                    "box": [bx1, by1, bx2, by2]  # needed for split logic
                })

            # Special split logic for P1
            display_items = []
            if name == "p1_composite":
                hand_dets, furu_dets = self.detector.split_p1_composite(dets)
                
                # Hand
                sorted_hand = self.detector.sort_detections(hand_dets, "x")
                h_cards = [d["card"] for d in sorted_hand]
                state["p1_hand"] = h_cards
                display_items.append(("p1_hand", h_cards))
                
                # Furu
                sorted_furu = self.detector.sort_detections(furu_dets, "x")
                f_cards = [d["card"] for d in sorted_furu]
                state["p1_furu"] = f_cards
                display_items.append(("p1_furu", f_cards))
            else:
                strategy = mahjong_regions.SORT_STRATEGY.get(name, "x")
                sorted_dets = self.detector.sort_detections(dets, strategy)
                cards = [d["card"] for d in sorted_dets]
                state[name] = cards
                display_items.append((name, cards))

            # --- Result rows ---
            # We use the same crop image for both if split
            plotted = results[0].plot()
            rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
            ph, pw = rgb.shape[:2]
            s = min(380 / max(pw, 1), 100 / max(ph, 1), 1.0)
            if s < 1.0:
                rgb = cv2.resize(rgb, (int(pw * s), int(ph * s)))
            pil_thumb = Image.fromarray(rgb)
            tk_thumb = ImageTk.PhotoImage(pil_thumb)
            self._result_images.append(tk_thumb) # keep ref

            for sub_name, sub_cards in display_items:
                rf = ttk.Frame(self.res_frame, relief="groove", borderwidth=1)
                rf.pack(fill=tk.X, pady=1, padx=2)

                ttk.Label(rf, text=f"{sub_name}  ({len(sub_cards)})",
                          font=("Arial", 9, "bold")).pack(anchor=tk.W)
                
                # Reuse the same thumbnail for both splits (shows all boxes)
                lbl_img = tk.Label(rf, image=tk_thumb)
                lbl_img.pack(anchor=tk.W)

                txt = ", ".join(sub_cards) if sub_cards else "(empty)"
                tk.Label(rf, text=txt, wraplength=380, justify=tk.LEFT,
                         bg="#e8e8e8", font=("Consolas", 8)).pack(fill=tk.X)

        self.game_state = state

        # ---- Status model inference (full screenshot) ----
        self._do_status_detect()

    def _do_status_detect(self):
        """Run status model inference on the current full screenshot."""
        if self.status_model is None or self.current_pil is None:
            return

        try:
            result = status_predict(
                self.status_model, self.current_pil,
                self.status_device, det_threshold=0.3
            )
            self.status_result = result

            # Update status labels
            active_str = "\u2705 进行中" if result['status_active'] else "\u274c 结算/动画"
            self.lbl_game_status.config(text=f"游戏状态: {active_str}")

            action_names = [f"{a['label']}({a['score']:.2f})" for a in result['actions']]
            self.lbl_actions.config(
                text=f"操作按钮: {', '.join(action_names) if action_names else '无'}"
            )

            # Store in game_state for agent
            self.game_state['_status_active'] = result['status_active']
            self.game_state['_status_state'] = result['state']
            self.game_state['_status_actions'] = result['actions']

        except Exception as e:
            print(f"[status] Inference error: {e}")
            self.lbl_game_status.config(text="游戏状态: (错误)")

    # ----------------------------------------------------------
    # Public API for agent
    # ----------------------------------------------------------
    def get_game_state(self):
        return dict(self.game_state)


# ============================================================
if __name__ == "__main__":
    # Load saved region configurations from JSON
    mahjong_regions.load_overrides()
    
    app = MahjongGUI()
    app.mainloop()
