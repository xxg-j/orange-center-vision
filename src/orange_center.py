#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
橘子底部几何中心识别程序

功能
----
1. 图像模式 (--image 路径)      : 对一张照片识别"正对镜头的那颗橘子（青橘）"，标出底部几何中心，输出标定图。
2. 摄像头模式 (--camera)        : 用摄像头实时识别并打印/保存中心坐标（需 OpenCV）。

几何中心定义
------------
取正对镜头的橘子"圆形正面"的圆心作为底部几何中心：先用 GrabCut 图割把前景橘从
背景橘 / 手 / 篮子中分离，再取最大轮廓，用「最小外接圆圆心 + 质心」双重估计
（最小外接圆受手指遮挡影响更小，作为主结果）。

依赖
----
- numpy, Pillow: 必需
- opencv-python: 推荐（GrabCut/轮廓更稳）。未安装时会退回纯 numpy 颜色分割。

坐标说明
--------
- px: 图像像素坐标 (x 向右, y 向下)，原点左上角。
- norm: 相对图像宽高的归一化坐标 (0..1)。
- 摄像头模式如后续要做"真实物理坐标"，需另外做相机标定/透视映射，本程序先输出像素中心。
"""

import argparse
import json
import os
import sys

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------------------------------- #
# 基础：色彩分割（纯 numpy，兜底用）
# --------------------------------------------------------------------------- #
def rgb_to_hsv_np(rgb01):
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    d_safe = np.maximum(d, 1e-9)
    h = np.zeros_like(mx)
    h = np.where((mx == r), ((g - b) / d_safe) % 6.0, h)
    h = np.where((mx == g), ((b - r) / d_safe) + 2.0, h)
    h = np.where((mx == b), ((r - g) / d_safe) + 4.0, h)
    h = h * 60.0
    h = np.where(d <= 0.0, 0.0, h)
    s = np.where(mx > 0.0, d / np.maximum(mx, 1e-9), 0.0)
    v = mx
    return h, s, v


def mask_orange(rgb01, hmin=40.0, hmax=140.0, smin=0.80, vmin=0.20):
    h, s, v = rgb_to_hsv_np(rgb01)
    return (h >= hmin) & (h <= hmax) & (s >= smin) & (v >= vmin)


# --------------------------------------------------------------------------- #
# 方法一：GrabCut + 轮廓（OpenCV，推荐）
# --------------------------------------------------------------------------- #
def detect_with_opencv(bgr):
    H, W = bgr.shape[:2]
    # 前景橘通常位于画面中央：给一个留边、居中的种子矩形
    rect = (int(W * 0.16), int(H * 0.04), int(W * 0.70), int(H * 0.88))
    rect = (max(0, rect[0]), max(0, rect[1]),
            min(W - 1, rect[0] + rect[2]) - rect[0],
            min(H - 1, rect[1] + rect[3]) - rect[1])

    mask = np.zeros((H, W), np.uint8)
    bgm = np.zeros((1, 65), np.float64)
    fgm = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgm, fgm, 5, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')
    fg_bool = fg > 0
    if int(fg_bool.sum()) < 0.02 * W * H:
        return None

    # 绿色主导掩码：绿橙在低饱和(网络摄像头/室内光)下用 G 通道占优判断，
    # 肤色(R>G)与白/灰背景(R≈G≈B)都会被剔除。
    b, g, r = (bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16),
               bgr[:, :, 2].astype(np.int16))
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.int16)
    green = (fg_bool & (g > r + 3) & (g > b + 3) & (v >= 40))
    green_u8 = (green * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(green_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 0.02 * W * H:
        return None

    # 凸包填充：补回偏黄/偏暗（非绿色主导）的下半部分，避免中心上移
    hull = cv2.convexHull(c)
    filled = np.zeros((H, W), np.uint8)
    cv2.drawContours(filled, [hull], -1, 255, thickness=-1)

    ys, xs = np.nonzero(filled)
    cent_cx = float(xs.mean())
    cent_cy = float(ys.mean())

    # 最大内切圆（距离变换峰值）：圆面最深处，即几何中心，抗遮挡
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)

    (ccx, ccy), radius = cv2.minEnclosingCircle(hull)
    pts = hull.reshape(-1, 2).astype(np.float64)
    fit_c = fit_circle(pts)

    return {
        "found": True,
        # 主中心：绿色块凸包的最大内切圆圆心（= 果脐/圆面几何中心）
        "center": (float(max_loc[0]), float(max_loc[1])),
        "centroid": (cent_cx, cent_cy),
        "max_inscribed": (float(max_loc[0]), float(max_loc[1]), float(max_val)),
        "min_enclosing_circle": (float(ccx), float(ccy), float(radius)),
        "circle_fit": fit_c,
        "area": float(area),
        "n_pixels": int(filled.sum() / 255),
        "image_w": W,
        "image_h": H,
        "method": "grabcut",
    }


def fit_circle(points):
    """Kasa 最小二乘圆拟合。points: Nx2 [x,y]。返回 (cx, cy, r) 或 None。"""
    if points.shape[0] < 3:
        return None
    x = points[:, 0]
    y = points[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx = sol[0] / 2.0
    cy = sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    return (float(cx), float(cy), float(np.sqrt(max(r2, 0.0))))


# --------------------------------------------------------------------------- #
# 方法二：纯 numpy 颜色分割（无 OpenCV 兜底）
# --------------------------------------------------------------------------- #
def detect_with_numpy(rgb):
    H, W, _ = rgb.shape
    mask = mask_orange(rgb.astype(np.float32) / 255.0)
    ys, xs = np.nonzero(mask)
    if len(xs) < 0.04 * W * H:
        return None
    # 简单取掩码质心（兜底，精度较低）
    cent_cx = float(xs.mean())
    cent_cy = float(ys.mean())
    area = float(len(xs))
    return {
        "found": True,
        "center": (cent_cx, cent_cy),
        "centroid": (cent_cx, cent_cy),
        "max_inscribed": None,
        "min_enclosing_circle": None,
        "circle_fit": None,
        "area": area,
        "n_pixels": len(xs),
        "image_w": W,
        "image_h": H,
        "method": "color",
    }


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def detect_orange_center(rgb):
    """rgb: HxWx3 uint8。返回 dict 或 None（未识别到）。"""
    if HAS_CV2:
        bgr = rgb[:, :, ::-1].copy()
        res = detect_with_opencv(bgr)
        if res:
            return res
    return detect_with_numpy(rgb)


def pick_center(res):
    """主结果中心：最大内切圆圆心（= 圆形正面/果脐的几何中心，抗遮挡）。
    返回 (中心, 半径)。无 OpenCV 时退回质心。"""
    maxi = res.get("max_inscribed")
    if maxi and len(maxi) == 3:
        return (maxi[0], maxi[1]), float(maxi[2])
    return res["center"], (res.get("min_enclosing_circle") or (None, None, None))[2]


# --------------------------------------------------------------------------- #
# 标注绘制
# --------------------------------------------------------------------------- #
def load_font(size):
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_marker(pil_img, cx, cy, r, extra=None, rings=None):
    img = pil_img.convert("RGB")
    draw = ImageDraw.Draw(img)
    W, H = img.size
    cx, cy = float(cx), float(cy)
    R = r if (r and r > 0) else min(W, H) * 0.20

    # 参考圆（外接圆 + 最小二乘拟合圆）
    for ring in (rings or []):
        rcx, rcy, rr, col = ring
        draw.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=col, width=3)

    draw.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(255, 0, 60), width=3)
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=(255, 0, 60), width=2)
    arm = R * 0.30
    draw.line([cx - arm, cy, cx + arm, cy], fill=(255, 0, 60), width=2)
    draw.line([cx, cy - arm, cx, cy + arm], fill=(255, 0, 60), width=2)
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 0, 60))

    font = load_font(20)
    txt = "Center (px): (%.1f, %.1f)" % (cx, cy)
    tw = draw.textlength(txt, font=font)
    pad = 8
    x0 = max(0, cx + R + 8)
    y0 = cy - 14
    x0 = min(x0, W - tw - pad * 2)
    draw.rectangle([x0, y0, x0 + tw + pad * 2, y0 + 30], fill=(255, 255, 255))
    draw.text((x0 + pad, y0 + 4), txt, fill=(200, 0, 0), font=font)

    if extra:
        ex, ey = 12, 12
        for i, line in enumerate(extra):
            ly = ey + i * 26
            tw2 = draw.textlength(line, font=font)
            draw.rectangle([ex, ly, ex + tw2 + 14, ly + 28], fill=(255, 255, 255))
            draw.text((ex + 7, ly + 4), line, fill=(0, 0, 0), font=font)
    return img


# --------------------------------------------------------------------------- #
# 处理
# --------------------------------------------------------------------------- #
def process_image(path, out_path, json_path):
    img = Image.open(path).convert("RGB")
    rgb = np.asarray(img)
    W, H = img.size
    res = detect_orange_center(rgb)
    if not res:
        print("no orange detected: %s" % path)
        return None

    (cx, cy), r = pick_center(res)
    mec = res.get("min_enclosing_circle")      # (ccx,ccy,radius)
    circ = res.get("circle_fit")                # (cx,cy,r) or None
    maxi = res.get("max_inscribed")
    r_draw = r or (circ[2] if circ else res.get("area"))

    rings = []
    if mec:
        rings.append((mec[0], mec[1], mec[2], (255, 0, 60)))   # 红：外接圆
    if circ:
        rings.append((circ[0], circ[1], circ[2], (60, 120, 255)))  # 蓝：LS 拟合圆

    extra = [
        "Geometric center (px): (%.1f, %.1f)" % (cx, cy),
        "Normalized: (%.4f, %.4f)" % (cx / W, cy / H),
        "For reference: Centroid=%s" % (
            "(%.0f,%.0f)" % (res["centroid"][0], res["centroid"][1])),
        "MaxInscribed: %s" % (
            "(%.0f,%.0f) r=%.0f" % (maxi[0], maxi[1], maxi[2]) if maxi else "n/a"),
        "Pixels: %d  Area: %.0f" % (res["n_pixels"], res["area"]),
    ]
    if mec:
        extra.append("Enclosing circle: c=(%.1f,%.1f) r=%.1f" % (mec[0], mec[1], mec[2]))
    if circ:
        extra.append("LS circle: c=(%.1f,%.1f) r=%.1f" % circ)

    out = draw_marker(img, cx, cy, r_draw, extra, rings)
    out.save(out_path)
    print("saved image: %s" % out_path)
    print("center(px): %.1f, %.1f   center(norm): %.4f, %.4f" % (cx, cy, cx / W, cy / H))

    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"image": path, "size": [W, H], "center_px": [cx, cy],
                       "center_norm": [cx / W, cy / H],
                       "centroid_px": list(res["centroid"]),
                       "max_inscribed_px": (list(maxi) if maxi else None),
                       "min_enclosing_circle": res.get("min_enclosing_circle"),
                       "circle_fit": circ, "area": res["area"],
                       "n_pixels": res["n_pixels"], "method": res.get("method")},
                      f, ensure_ascii=False, indent=2)
        print("saved json: %s" % json_path)
    return res


def process_camera(camera_index=0, out_dir="."):
    if not HAS_CV2:
        print("camera mode requires opencv-python.")
        return
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("cannot open camera.")
        return
    os.makedirs(out_dir, exist_ok=True)
    print("SPACE=save frame+coords, Q=quit")
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (960, 720))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detect_orange_center(rgb)
        disp = frame.copy()
        if res:
            (cx, cy), r = pick_center(res)
            cv2.circle(disp, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.circle(disp, (int(cx), int(cy)), max(10, int(r)), (0, 0, 255), 2)
            cv2.putText(disp, "(%.0f,%.0f)" % (cx, cy), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        else:
            cv2.putText(disp, "no orange", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("orange center", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            fn = os.path.join(out_dir, "frame_%03d.png" % frame_i)
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(fn)
            with open(os.path.join(out_dir, "frame_%03d.json" % frame_i), "w", encoding="utf-8") as f:
                json.dump({"index": frame_i, "found": bool(res),
                           "center_px": ([cx, cy] if res else None)}, f,
                          ensure_ascii=False, indent=2)
            print("saved %s center=%s" % (fn, ("(%.1f,%.1f)" % (cx, cy)) if res else "none"))
            frame_i += 1
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Orange bottom geometric-center detector")
    ap.add_argument("--image", help="image path")
    ap.add_argument("--camera", action="store_true", help="camera realtime mode")
    ap.add_argument("--index", type=int, default=0, help="camera index")
    ap.add_argument("--out", default=None, help="output marked image path")
    ap.add_argument("--json", default=None, help="output coordinates json path")
    args = ap.parse_args(argv)

    if args.camera:
        process_camera(args.index)
    elif args.image:
        out = args.out or (os.path.splitext(args.image)[0] + "_centered.png")
        jp = args.json or (os.path.splitext(args.image)[0] + "_center.json")
        process_image(args.image, out, jp)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
