# mahjong_regions.py
# Region definitions for Mahjong Soul (1920x1080 base resolution)
#
# Each region is a list of 4 corner points [[x,y], ...] in order:
#   TL (top-left), TR (top-right), BR (bottom-right), BL (bottom-left)
# This allows arbitrary quadrilateral selection for perspective correction.

import cv2
import numpy as np
import json
import os

# Helper: convert old rect (x1,y1,x2,y2) to quad corners
def _rect2quad(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

# ---- Default Region Coordinates (quad format) ----
# Note: "p1_hand" and "p1_furu" are dynamically split from "p1_composite"
REGIONS = {
    # Player 1 (Self) - Hand + Furu combined (300->1920) to handle dynamic split
    "p1_composite": _rect2quad(300, 950, 1920, 1080),
    "p1_river":     _rect2quad(750, 650, 1170, 920),

    # Player 2 (Right) - tiles rotated 90 CW on screen
    "p2_furu":      _rect2quad(1650, 150, 1920, 500),
    "p2_river":     _rect2quad(1170, 450, 1450, 800),

    # Player 3 (Top/Across) - tiles rotated 180 on screen
    "p3_furu":      _rect2quad(300, 0, 800, 120),
    "p3_river":     _rect2quad(750, 180, 1170, 450),

    # Player 4 (Left) - tiles rotated 90 CCW on screen
    "p4_furu":      _rect2quad(0, 600, 250, 1000),
    "p4_river":     _rect2quad(470, 450, 750, 800),
}

# ---- Rotation to make tiles upright for YOLO ----
REGION_ROTATION = {
    "p1_composite": None,
    "p1_river":     None,
    "p2_furu":      cv2.ROTATE_90_CLOCKWISE,
    "p2_river":     cv2.ROTATE_90_CLOCKWISE,
    "p3_furu":      cv2.ROTATE_180,
    "p3_river":     cv2.ROTATE_180,
    "p4_furu":      cv2.ROTATE_90_COUNTERCLOCKWISE,
    "p4_river":     cv2.ROTATE_90_COUNTERCLOCKWISE,
}

# ---- Sorting strategy per region ----
SORT_STRATEGY = {
    "p1_composite": "x",
    "p1_river":     "grid",
    "p2_furu":      "x",
    "p2_river":     "grid",
    "p3_furu":      "x",
    "p3_river":     "grid",
    "p4_furu":      "x",
    "p4_river":     "grid",
}

# ---- Target Aspect Ratios (Physical Width / Height) ----
# Used to fix perspective distortion during warp.
# Based on Tile Aspect Ratio ~0.75 (3:4)
REGION_ASPECT_RATIOS = {
    "p1_composite": 14.0,  # Hand(14) + Furu(var) -> wide
    "p1_river":     4.5,   # 6 tiles * 0.75
    "p2_furu":      0.2,   # Vertical long strip ~12 tiles -> 1/(12*0.75) = 1/9 = 0.11
    "p2_river":     0.22,  # Vertical 6 tiles -> 1/(6*0.75) = 0.22
    "p3_furu":      10.0,
    "p3_river":     4.5,
    "p4_furu":      0.2,
    "p4_river":     0.22,
}

# ---- Perspective Warp ----
def warp_quad(img, quad_pts, target_ratio=None):
    """
    Given an image and 4 corner points (TL, TR, BR, BL),
    apply perspective transform to produce an upright rectangle.
    
    If target_ratio (w/h) is provided, output height is calculated
    from width / ratio to fix perspective stretching.
    """
    pts = np.array(quad_pts, dtype=np.float32)

    # Compute output width/height from the quad edges
    w_top = np.linalg.norm(pts[1] - pts[0])
    w_bot = np.linalg.norm(pts[2] - pts[3])
    h_left = np.linalg.norm(pts[3] - pts[0])
    h_right = np.linalg.norm(pts[2] - pts[1])

    # Default logic: preserve source pixels
    out_w = int(max(w_top, w_bot))
    out_h = int(max(h_left, h_right))

    # Apply aspect ratio correction if requested
    if target_ratio is not None and target_ratio > 0:
        # If ratio > 1 (horizontal), trust width
        if target_ratio >= 1.0:
             out_h = int(out_w / target_ratio)
        else:
        # If ratio < 1 (vertical), trust height
             out_w = int(out_h * target_ratio)
    
    if out_w < 1: out_w = 1
    if out_h < 1: out_h = 1

    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, M, (out_w, out_h))


# ---- Config Persistence ----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "config", "regions_config.json")


def load_overrides():
    """Load region coordinates and aspect ratios from JSON config file."""
    global REGION_ASPECT_RATIOS
    if os.path.exists(_CONFIG_PATH):
        try:
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            
            # Load regions (backward compatible)
            if "regions" in saved:
                # New format: {"regions": {...}, "aspect_ratios": {...}}
                regions_data = saved["regions"]
                ratios_data = saved.get("aspect_ratios", {})
            else:
                # Old format: directly a dict of regions
                regions_data = saved
                ratios_data = {}
            
            for k, v in regions_data.items():
                if k in REGIONS:
                    # Support both old rect [x1,y1,x2,y2] and new quad [[x,y],...]
                    if len(v) == 4 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v):
                        REGIONS[k] = [list(p) for p in v]
                    elif len(v) == 4 and all(isinstance(p, (int, float)) for p in v):
                        REGIONS[k] = _rect2quad(int(v[0]), int(v[1]), int(v[2]), int(v[3]))
            
            # Load aspect ratios
            for k, ratio in ratios_data.items():
                if k in REGION_ASPECT_RATIOS:
                    REGION_ASPECT_RATIOS[k] = float(ratio) if ratio else 0.0
            
            print(f"[regions] Loaded overrides from {_CONFIG_PATH}")
        except Exception as e:
            print(f"[regions] Failed to load overrides: {e}")


def save_overrides(regions_dict, ratios_dict=None):
    """Save region coordinates and aspect ratios to JSON config file."""
    if ratios_dict is None:
        ratios_dict = REGION_ASPECT_RATIOS
    
    out = {
        "regions": {},
        "aspect_ratios": {}
    }
    
    for k, v in regions_dict.items():
        out["regions"][k] = [[int(p[0]), int(p[1])] for p in v]
    
    for k, ratio in ratios_dict.items():
        out["aspect_ratios"][k] = float(ratio) if ratio else 0.0
    
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=4)
    print(f"[regions] Saved to {_CONFIG_PATH}")
