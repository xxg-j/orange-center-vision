#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
橘子底部几何中心 —— 实时摄像头调试程序

自己运行后会出现一个窗口，实时显示摄像头画面：
  - 红色十字/中心点 = 几何中心（最大内切圆圆心，即果脐/圆面中心）
  - 红色大圆 = 最小外接圆，蓝色圆 = 最小二乘拟合圆
  - 画面下方显示实时中心坐标（像素 + 归一化）

快捷键 / 按钮：
  - S 或 空格  保存当前帧（标定图 + 坐标 JSON）到 save 目录
  - Q 或 Esc   退出

用法：
  python orange_cam_live.py                # 默认摄像头 0，显示宽 640
  python orange_cam_live.py --index 1      # 换摄像头
  python orange_cam_live.py --width 960    # 更大显示/更高精度
  python orange_cam_live.py --detect-every 2  # 每 2 帧算一次，更流畅
"""

import argparse
import json
import os
import sys
import threading
import time
import tkinter as tk

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orange_center as oc


MARK = (255, 0, 60)     # 主中心红色
RING_ENC = (255, 0, 60)  # 外接圆红
RING_FIT = (60, 120, 255)  # LS 拟合圆蓝


def open_camera(index):
    """按可靠程度依次尝试各种 Windows 摄像头后端。返回 (cap, 后端名)。"""
    for name, be in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]:
        try:
            cap = cv2.VideoCapture(index, be)
        except Exception:
            cap = None
        if cap is not None and cap.isOpened():
            return cap, name
        if cap is not None:
            cap.release()
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return cap, "default"
    return None, None


def render_frame(bgr, center, res):
    """把检测结果画到帧上，返回 PIL Image。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)

    if res and center:
        cx, cy = center
        mec = res.get("min_enclosing_circle")
        circ = res.get("circle_fit")
        if mec:
            d.ellipse([mec[0] - mec[2], mec[1] - mec[2], mec[0] + mec[2], mec[1] + mec[2]],
                      outline=RING_ENC, width=3)
        if circ:
            d.ellipse([circ[0] - circ[2], circ[1] - circ[2], circ[0] + circ[2], circ[1] + circ[2]],
                      outline=RING_FIT, width=3)

        # 十字 + 中心点
        arm = 28
        d.line([cx - arm, cy, cx + arm, cy], fill=MARK, width=3)
        d.line([cx, cy - arm, cx, cy + arm], fill=MARK, width=3)
        d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=MARK, width=2)
        d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=MARK)

        W, H = res["image_w"], res["image_h"]
        lines = [
            "Center (px): (%.1f, %.1f)" % (cx, cy),
            "Norm: (%.4f, %.4f)" % (cx / W, cy / H),
        ]
        _textbox(d, 12, 12, lines, fill=(255, 255, 255), fg=(200, 0, 0))
    else:
        _textbox(d, 12, 12, ["未识别到橘子", "请把橘子底部朝向镜头"], fill=(255, 255, 255), fg=(0, 0, 0))

    # 图例
    _textbox(d, 12, img.height - 66, ["红=外接圆  蓝=拟合圆  按 S 保存  Q 退出"],
             fill=(255, 255, 255), fg=(0, 0, 0))
    return img


def _textbox(draw, x, y, lines, fill, fg):
    font = oc.load_font(18)
    pad = 8
    h = 0
    widths = [draw.textlength(l, font=font) for l in lines]
    for l in lines:
        h += 26
    draw.rectangle([x, y, x + max(widths) + pad * 2, y + h], fill=fill)
    yy = y + 4
    for l in lines:
        draw.text((x + pad, yy), l, fill=fg, font=font)
        yy += 26


def _rescale_det(res, scale):
    """把在降采样图上算出的结果坐标换算回显示尺寸坐标。"""
    inv = 1.0 / scale
    out = dict(res)
    if out.get("center"):
        out["center"] = (out["center"][0] * inv, out["center"][1] * inv)
    if out.get("centroid"):
        out["centroid"] = (out["centroid"][0] * inv, out["centroid"][1] * inv)
    if out.get("max_inscribed"):
        out["max_inscribed"] = (out["max_inscribed"][0] * inv, out["max_inscribed"][1] * inv,
                                out["max_inscribed"][2] * inv)
    if out.get("min_enclosing_circle"):
        m = out["min_enclosing_circle"]
        out["min_enclosing_circle"] = (m[0] * inv, m[1] * inv, m[2] * inv)
    if out.get("circle_fit"):
        c = out["circle_fit"]
        out["circle_fit"] = (c[0] * inv, c[1] * inv, c[2] * inv)
    out["image_w"] = round(out["image_w"] * inv)
    out["image_h"] = round(out["image_h"] * inv)
    return out


class OrangeCamApp:
    def __init__(self, root, cap, width, detect_every, save_dir, detect_width=None):
        self.root = root
        self.cap = cap
        self.width = width
        self.detect_every = detect_every
        self.save_dir = save_dir
        self.detect_width = detect_width or min(480, width)
        os.makedirs(save_dir, exist_ok=True)

        self._lock = threading.Lock()
        self.latest = None       # 显示尺寸 BGR
        self.center = None
        self.res = None
        self.frame_no = 0
        self.running = True
        self.saved = 0

        root.title("橘子底部几何中心 · 实时识别")

        top = tk.Frame(root)
        top.pack(fill="x")
        tk.Button(top, text="保存当前帧 (S/空格)", command=self.save_frame).pack(side="left", padx=4, pady=4)
        tk.Button(top, text="退出 (Q/Esc)", command=self.quit).pack(side="left", padx=4, pady=4)
        self.status = tk.Label(root, text="正在启动…", anchor="w", justify="left")
        self.status.pack(fill="x", padx=6)
        self.canvas = tk.Label(root)
        self.canvas.pack()

        root.bind("<s>", lambda e: self.save_frame())
        root.bind("<S>", lambda e: self.save_frame())
        root.bind("<space>", lambda e: self.save_frame())
        root.bind("<q>", lambda e: self.quit())
        root.bind("<Q>", lambda e: self.quit())
        root.bind("<Escape>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.thread.start()
        self._video_loop()

    def _detect_loop(self):
        while self.running:
            with self._lock:
                f = None if self.latest is None else self.latest.copy()
            if f is not None:
                # 降采样提速，坐标换算回显示尺寸
                h, w = f.shape[:2]
                if w > self.detect_width:
                    scale = self.detect_width / w
                    fd = cv2.resize(f, (self.detect_width, max(1, int(h * scale))))
                else:
                    fd = f
                    scale = 1.0
                try:
                    res = oc.detect_orange_center(cv2.cvtColor(fd, cv2.COLOR_BGR2RGB))
                except Exception:
                    res = None
                if res:
                    res = _rescale_det(res, scale)
                    (cx, cy), _r = oc.pick_center(res)
                    center = (cx, cy)
                else:
                    center = None
                with self._lock:
                    self.center = center
                    self.res = res
            time.sleep(0.02)

    def _video_loop(self):
        if not self.running:
            return
        ok, frame = self.cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            nh = max(1, int(h * self.width / w))
            disp = cv2.resize(frame, (self.width, nh))
            self.frame_no += 1
            with self._lock:
                self.latest = disp
                center = self.center
                res = self.res
            img = render_frame(disp, center, res)
            photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=photo)
            self.canvas.image = photo

            if res and center:
                W, H = res["image_w"], res["image_h"]
                self.status.config(text=(
                    "已识别  中心=(%.1f, %.1f)px  归一化=(%.4f, %.4f)   帧=%d   按 S 保存 / Q 退出"
                    % (center[0], center[1], center[0] / W, center[1] / H, self.frame_no)))
            else:
                self.status.config(text="未识别到橘子（把橘子底部朝向镜头）  帧=%d   按 S 保存 / Q 退出" % self.frame_no)
        else:
            self.status.config(text="摄像头读取失败，请检查")
        self.root.after(30, self._video_loop)

    def save_frame(self):
        with self._lock:
            f = None if self.latest is None else self.latest.copy()
            center = self.center
            res = self.res
        if f is None:
            self.status.config(text="还没有画面可保存")
            return
        img = render_frame(f, center, res)
        fn = os.path.join(self.save_dir, "shot_%03d.png" % self.saved)
        img.save(fn)
        meta = {"index": self.saved, "frame": self.frame_no, "found": bool(res),
                "center_px": list(center) if center else None}
        if res:
            meta["center_norm"] = [center[0] / res["image_w"], center[1] / res["image_h"]]
            meta["centroid_px"] = list(res["centroid"])
            meta["max_inscribed_px"] = list(res["max_inscribed"]) if res.get("max_inscribed") else None
            meta["min_enclosing_circle"] = res.get("min_enclosing_circle")
            meta["circle_fit"] = res.get("circle_fit")
        jp = os.path.join(self.save_dir, "shot_%03d.json" % self.saved)
        with open(jp, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2)
        self.saved += 1
        self.status.config(text="已保存 %s (第 %d 张)" % (os.path.basename(fn), self.saved))

    def quit(self):
        self.running = False
        self.cap.release()
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description="橘子底部几何中心·实时调试")
    ap.add_argument("--index", type=int, default=0, help="摄像头索引")
    ap.add_argument("--width", type=int, default=640, help="显示/识别宽度")
    ap.add_argument("--detect-width", type=int, default=None, help="识别降采样宽度（更快，默认480）")
    ap.add_argument("--detect-every", type=int, default=1, help="每几帧做一次识别")
    ap.add_argument("--save-dir", default=None, help="保存目录")
    args = ap.parse_args(argv)

    cap, tag = open_camera(args.index)
    if cap is None:
        print("无法打开摄像头（索引 %d）。请确认摄像头已连接、未被其他程序占用。" % args.index)
        sys.exit(1)

    save_dir = args.save_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cam_test")
    root = tk.Tk()
    OrangeCamApp(root, cap, args.width, args.detect_every, save_dir, args.detect_width)
    root.mainloop()
    print("已退出，保存的帧在: %s" % save_dir)


if __name__ == "__main__":
    main()
