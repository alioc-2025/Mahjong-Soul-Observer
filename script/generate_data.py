"""
合成数据生成器 v3  —— 鲁棒性增强版
============================================
相比 v2 的改进:
  1. 每张牌独立透视变换 (模拟 3D 效果下不同位置的视角差异)
  2. 小角度仿射旋转 (±15°)
  3. 更大的缩放抖动 (60%-120%)
  4. 运动模糊 (模拟窗口拖动/快速出牌动画)
  5. 更强的高斯模糊 (k=3~7)
  6. 更低的 JPEG 质量 (40-95)
  7. 更宽的亮度/对比度范围 (0.5-1.5)
  8. 分辨率降采样→上采样 (模拟低分辨率截图)
  9. 数据量: 15000 train + 1500 val
"""

import cv2
import numpy as np
import os
import random
import math
from tqdm import tqdm
import config

# ============================================================
# Paths & Params
# ============================================================
TEMPLATE_DIR = "templates"
OUTPUT_DIR = "data/dataset"

NUM_TRAIN = 15000
NUM_VAL = 1500

for split in ['train', 'val']:
    os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

# ============================================================
# Template Loading
# ============================================================
def load_templates():
    templates = {}
    for class_name in config.CLASS_NAMES:
        path = os.path.join(TEMPLATE_DIR, f"{class_name}.png")
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.shape[2] == 3:
                    alpha = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
                    img = np.dstack([img, alpha])
                templates[class_name] = img
    return templates

# ============================================================
# Alpha Overlay
# ============================================================
def overlay_image_alpha(bg, fg, x, y):
    h_bg, w_bg = bg.shape[:2]
    h_fg, w_fg = fg.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w_fg, w_bg), min(y + h_fg, h_bg)
    fx1, fy1 = x1 - x, y1 - y
    fx2, fy2 = fx1 + (x2 - x1), fy1 + (y2 - y1)
    if x2 <= x1 or y2 <= y1:
        return bg
    bg_roi = bg[y1:y2, x1:x2].astype(np.float32)
    fg_roi = fg[fy1:fy2, fx1:fx2]
    if fg_roi.shape[2] == 4:
        a = fg_roi[:, :, 3:4].astype(np.float32) / 255.0
        blended = a * fg_roi[:, :, :3].astype(np.float32) + (1 - a) * bg_roi
        bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    else:
        bg[y1:y2, x1:x2] = fg_roi[:, :, :3]
    return bg

# ============================================================
# Shadow
# ============================================================
def add_tile_shadow(tile_img, shadow_offset=2, shadow_alpha=0.3):
    h, w = tile_img.shape[:2]
    canvas = np.zeros((h + shadow_offset, w + shadow_offset, 4), dtype=np.uint8)
    shadow = np.zeros((h, w, 4), dtype=np.uint8)
    mask = tile_img[:, :, 3] > 128 if tile_img.shape[2] == 4 else np.ones((h, w), dtype=bool)
    shadow[mask] = [30, 30, 30, int(255 * shadow_alpha)]
    canvas[shadow_offset:shadow_offset+h, shadow_offset:shadow_offset+w] = shadow
    canvas[0:h, 0:w] = tile_img
    return canvas

# ============================================================
# Per-Tile Color Augmentation  (v3: wider range)
# ============================================================
def augment_tile_color(tile_img):
    img = tile_img.copy()
    has_alpha = img.shape[2] == 4
    if has_alpha:
        alpha_ch = img[:, :, 3:4]
        bgr = img[:, :, :3]
    else:
        bgr = img

    # Brightness 0.5-1.5  (was 0.7-1.3)
    brightness = random.uniform(0.5, 1.5)
    bgr = np.clip(bgr.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    # Contrast 0.6-1.4  (was 0.8-1.2)
    contrast = random.uniform(0.6, 1.4)
    mean = np.mean(bgr)
    bgr = np.clip((bgr.astype(np.float32) - mean) * contrast + mean, 0, 255).astype(np.uint8)

    # Hue / Saturation shift
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-15, 15)) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if has_alpha:
        return np.dstack([bgr, alpha_ch])
    return bgr

# ============================================================
# NEW: Per-Tile Perspective Warp  (模拟 3D 透视变形)
# ============================================================
def perspective_warp_tile(tile_img, max_shift_ratio=0.15):
    """
    对单张牌做随机透视变换。
    max_shift_ratio: 四角最大偏移比例 (相对于宽/高)。
    返回变换后的图像 (尺寸可能略变)。
    """
    h, w = tile_img.shape[:2]
    # 小牌不做透视 (避免极端变形)
    if w < 8 or h < 8:
        return tile_img

    sx = w * max_shift_ratio
    sy = h * max_shift_ratio

    # 原始四角
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    # 每个角随机偏移
    dst = np.array([
        [random.uniform(0, sx),       random.uniform(0, sy)],
        [w - random.uniform(0, sx),   random.uniform(0, sy)],
        [w - random.uniform(0, sx),   h - random.uniform(0, sy)],
        [random.uniform(0, sx),       h - random.uniform(0, sy)],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    # 输出尺寸保持原始大小
    warped = cv2.warpPerspective(tile_img, M, (w, h),
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(0, 0, 0, 0))
    return warped

# ============================================================
# NEW: Small-Angle Affine Rotation  (±15°)
# ============================================================
def rotate_tile_small(tile_img, max_angle=15):
    """
    对牌做小角度旋转 (保留alpha, 黑色背景)。
    """
    h, w = tile_img.shape[:2]
    if w < 6 or h < 6:
        return tile_img, 0

    angle = random.uniform(-max_angle, max_angle)
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

    # 计算新边界
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(tile_img, M, (new_w, new_h),
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0, 0))
    return rotated, angle

# ============================================================
# NEW: Motion Blur Kernel
# ============================================================
def apply_motion_blur(img, ksize=None):
    if ksize is None:
        ksize = random.choice([3, 5, 7])
    angle = random.uniform(0, 180)
    M_rot = cv2.getRotationMatrix2D((ksize // 2, ksize // 2), angle, 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    kernel = cv2.warpAffine(kernel, M_rot, (ksize, ksize))
    kernel /= kernel.sum() + 1e-8
    return cv2.filter2D(img, -1, kernel)

# ============================================================
# Background
# ============================================================
def make_game_like_background(h, w):
    bg_type = random.choice(['gradient', 'solid_dark', 'noise_dark', 'texture'])
    if bg_type == 'gradient':
        base = [random.randint(20, 60) for _ in range(3)]
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        for y_i in range(h):
            ratio = y_i / max(h - 1, 1)
            offset = int(30 * ratio)
            bg[y_i, :] = [min(b + offset, 255) for b in base]
    elif bg_type == 'solid_dark':
        color = [random.randint(15, 55) for _ in range(3)]
        bg = np.full((h, w, 3), color, dtype=np.uint8)
    elif bg_type == 'texture':
        # 类雀魂桌面纹理: 低频噪声 + 渐变
        color = np.array([random.randint(25, 55) for _ in range(3)], dtype=np.float32)
        bg = np.tile(color, (h, w, 1)).astype(np.float32)
        # 低频噪声
        small = np.random.randn(h // 8 + 1, w // 8 + 1, 3).astype(np.float32) * 12
        small_up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.clip(bg + small_up, 0, 255).astype(np.uint8)
    else:
        color = [random.randint(20, 50) for _ in range(3)]
        bg = np.full((h, w, 3), color, dtype=np.uint8)
        noise = np.random.randint(-10, 10, (h, w, 3), dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg

# ============================================================
# Main Sample Generation
# ============================================================
def generate_sample(templates, image_id, split):
    canvas_w = 640

    aspect_mode = random.choices(
        ['square', 'wide', 'medium', 'very_wide'],
        weights=[0.15, 0.35, 0.25, 0.25],
        k=1
    )[0]

    if aspect_mode == 'square':
        canvas_h = 640
        rows = random.randint(1, 4)
        cols = random.randint(1, 8)
    elif aspect_mode == 'wide':
        canvas_h = random.randint(80, 200)
        rows = 1
        cols = random.randint(3, 14)
    elif aspect_mode == 'medium':
        canvas_h = random.randint(200, 420)
        rows = random.randint(1, 3)
        cols = random.randint(2, 10)
    else:  # very_wide
        canvas_h = random.randint(50, 140)
        rows = 1
        cols = random.randint(5, 14)

    bg = make_game_like_background(canvas_h, canvas_w)
    labels = []

    # ---- Tile layout ----
    margin = 3
    usable_w = canvas_w - 2 * margin
    usable_h = canvas_h - 2 * margin
    ref_w, ref_h = 90, 130

    gap_factor = random.uniform(0.0, 0.10)

    w_limit_w = usable_w / (cols + max(cols - 1, 0) * gap_factor)
    w_limit_h = (usable_h / (rows + max(rows - 1, 0) * gap_factor)) * (ref_w / ref_h)
    base_w = max(min(w_limit_w, w_limit_h), 6)
    base_h = base_w * (ref_h / ref_w)

    mixed_orientation = random.random() < 0.12

    total_bw = cols * base_w + max(cols - 1, 0) * (base_w * gap_factor)
    total_bh = rows * base_h + max(rows - 1, 0) * (base_h * gap_factor)
    start_x = (canvas_w - total_bw) / 2
    start_y = (canvas_h - total_bh) / 2

    tile_names = [n for n in templates.keys() if n != 'empty_card']

    # Decide per-image augmentation flags
    do_perspective = random.random() < 0.5      # 50% 的图做透视
    do_small_rotate = random.random() < 0.35    # 35% 的图做小角度旋转
    perspective_strength = random.uniform(0.04, 0.18)  # 透视强度

    current_y = start_y
    for r in range(rows):
        current_x = start_x
        for c in range(cols):
            t_name = random.choice(tile_names)
            t_img = templates[t_name].copy()

            # 1. Color augmentation
            t_img = augment_tile_color(t_img)

            # 2. Scale jitter: 60%-120%  (was 90%-100%)
            scale_jitter = random.uniform(0.60, 1.20)
            this_w = max(int(base_w * scale_jitter), 4)
            this_h = max(int(base_h * scale_jitter), 6)

            # 3. Resize
            t_resized = cv2.resize(t_img, (this_w, this_h), interpolation=cv2.INTER_AREA)

            # 4. Per-tile perspective warp (NEW)
            if do_perspective and this_w >= 10 and this_h >= 10:
                t_resized = perspective_warp_tile(t_resized, max_shift_ratio=perspective_strength)

            # 5. Shadow (50%)
            if random.random() < 0.5 and this_w > 10:
                t_resized = add_tile_shadow(t_resized, shadow_offset=max(1, this_w // 20))

            # 6. 90-degree rotation for mixed orientation
            is_90rot = False
            if mixed_orientation:
                is_90rot = random.choice([True, False])
            if is_90rot:
                t_resized = cv2.rotate(t_resized, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # 7. Small-angle rotation (NEW)
            if do_small_rotate and not is_90rot and random.random() < 0.4:
                t_resized, _ = rotate_tile_small(t_resized, max_angle=12)

            # ---- Place on canvas ----
            slot_cx = current_x + (base_w / 2)
            slot_cy = current_y + (base_h / 2)
            final_h, final_w = t_resized.shape[:2]

            jx = slot_cx + random.uniform(-2.5, 2.5)
            jy = slot_cy + random.uniform(-2.5, 2.5)
            dest_x = int(jx - final_w / 2)
            dest_y = int(jy - final_h / 2)

            bg = overlay_image_alpha(bg, t_resized, dest_x, dest_y)

            # ---- YOLO Label ----
            if t_name in config.CLASS_NAMES:
                cls_id = config.CLASS_NAMES.index(t_name)
                vis_x1 = max(dest_x, 0)
                vis_y1 = max(dest_y, 0)
                vis_x2 = min(dest_x + final_w, canvas_w)
                vis_y2 = min(dest_y + final_h, canvas_h)
                if vis_x2 > vis_x1 and vis_y2 > vis_y1:
                    vis_cx = (vis_x1 + vis_x2) / 2.0
                    vis_cy = (vis_y1 + vis_y2) / 2.0
                    vis_w = vis_x2 - vis_x1
                    vis_h = vis_y2 - vis_y1
                    nx = max(0, min(1, vis_cx / canvas_w))
                    ny = max(0, min(1, vis_cy / canvas_h))
                    nw = max(0, min(1, vis_w / canvas_w))
                    nh = max(0, min(1, vis_h / canvas_h))
                    labels.append(f"{cls_id} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")

            current_x += base_w * (1 + gap_factor)
        current_y += base_h * (1 + gap_factor)

    # ============================================================
    # Global Post-Processing  (v3: much heavier)
    # ============================================================

    # 1. Gaussian blur (50%, k=3~7)
    if random.random() < 0.5:
        k = random.choice([3, 5, 7])
        bg = cv2.GaussianBlur(bg, (k, k), 0)

    # 2. Motion blur (20%)
    if random.random() < 0.20:
        bg = apply_motion_blur(bg, ksize=random.choice([3, 5, 7]))

    # 3. Resolution degradation (25%): downsample then upsample
    if random.random() < 0.25:
        factor = random.uniform(0.3, 0.7)
        small_h = max(8, int(canvas_h * factor))
        small_w = max(8, int(canvas_w * factor))
        down = cv2.resize(bg, (small_w, small_h), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(down, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

    # 4. JPEG compression (50%, quality 40-95)
    if random.random() < 0.50:
        quality = random.randint(40, 95)
        _, buf = cv2.imencode('.jpg', bg, [cv2.IMWRITE_JPEG_QUALITY, quality])
        bg = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # 5. Random global brightness/gamma shift (30%)
    if random.random() < 0.30:
        gamma = random.uniform(0.6, 1.6)
        lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                         for i in range(256)], dtype=np.uint8)
        bg = cv2.LUT(bg, lut)

    # 6. Salt & pepper noise (10%)
    if random.random() < 0.10:
        num = int(canvas_w * canvas_h * random.uniform(0.002, 0.01))
        for _ in range(num):
            py = random.randint(0, canvas_h - 1)
            px = random.randint(0, canvas_w - 1)
            bg[py, px] = random.choice([[0, 0, 0], [255, 255, 255]])

    # ---- Save ----
    img_path = os.path.join(OUTPUT_DIR, 'images', split, f"syn_{image_id:06d}.jpg")
    lbl_path = os.path.join(OUTPUT_DIR, 'labels', split, f"syn_{image_id:06d}.txt")
    cv2.imwrite(img_path, bg)
    with open(lbl_path, 'w') as f:
        f.write("\n".join(labels))


# ============================================================
def main():
    templates = load_templates()
    if not templates:
        print("No templates found!")
        return

    print(f"已加载 {len(templates)} 个牌面模板")
    for k, v in list(templates.items())[:1]:
        print(f"  示例: {k} shape={v.shape}")

    print(f"\n生成 {NUM_TRAIN} 张训练图 ...")
    for i in tqdm(range(NUM_TRAIN)):
        generate_sample(templates, i, 'train')

    print(f"生成 {NUM_VAL} 张验证图 ...")
    for i in tqdm(range(NUM_VAL)):
        generate_sample(templates, i, 'val')

    print("完成！")


if __name__ == "__main__":
    main()
