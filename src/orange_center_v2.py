#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""橘子底部几何中心 · 第二版（相机标定 + 真实物理坐标）

读取 calibration.json（平面标定，像素->毫米的单应矩阵 H），把识别到的橘子中心像素
映射为【工作平面上的真实毫米坐标 (X, Y)】。可选加载 intrinsics.json（棋盘内参）去畸变。

用法：
  python orange_center_v2.py            # 实时测量（需先做过平面标定）
  python orange_center_v2.py --image 图 # 对单张照片测量，输出标注图 + json
坐标约定：原点=标定参考矩形左上角；X 向右(mm)；Y 向下(mm)。
前提：把橘子底部放在（或与标定参考矩形同一深度/平面）上，坐标才准确。
"""

import argparse
import json
import os
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_calib as V
import orange_center as oc


MARK = (255, 0, 60)


def open_camera(index):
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


def load_calibration():
    """返回 (calib_dict, H, mtx, dist)。找不到标定则返回 (None...)。"""
    calib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")
    if not os.path.exists(calib_path):
        return None, None, None, None
    calib, H = V.load_plane_calib(calib_path)
    mtx = dist = None
    if calib.get("undistort"):
        ip = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intrinsics.json")
        if os.path.exists(ip):
            mtx, dist = V.load_intrinsics(ip)
    return calib, H, mtx, dist


def detect_native(bgr, detect_w):
    """在(可选降采样的)图上识别，返回原生坐标的结果、中心、半径。"""
    h, w = bgr.shape[:2]
    if w > detect_w:
        scale = detect_w / w
        fd = cv2.resize(bgr, (detect_w, int(h * scale)))
    else:
        fd = bgr
        scale = 1.0
    res = oc.detect_orange_center(cv2.cvtColor(fd, cv2.COLOR_BGR2RGB))
    if not res:
        return None, None, None
    inv = 1.0 / scale
    res = dict(res)
    res["center"] = (res["center"][0] * inv, res["center"][1] * inv)
    res["centroid"] = (res["centroid"][0] * inv, res["centroid"][1] * inv)
    res["max_inscribed"] = (res["max_inscribed"][0] * inv, res["max_inscribed"][1] * inv,
                            res["max_inscribed"][2] * inv)
    if res.get("min_enclosing_circle"):
        m = res["min_enclosing_circle"]
        res["min_enclosing_circle"] = (m[0]*inv, m[1]*inv, m[2]*inv)
    if res.get("circle_fit"):
        c = res["circle_fit"]
        res["circle_fit"] = (c[0]*inv, c[1]*inv, c[2]*inv)
    res["image_w"] = round(res["image_w"] * inv)
    res["image_h"] = round(res["image_h"] * inv)
    return res, res["center"], res["max_inscribed"][2]


def measure_mm(H, u, v):
    return V.px_to_mm(H, u, v)


def draw(bgr, res, center, radius, H, calib, extra):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)

    if calib and calib.get("src_px"):
        # 参考四边形
        pts = [(p[0], p[1]) for p in calib["src_px"]]
        d.polygon(pts, outline=(60, 160, 255))
        d.text((pts[0][0]+4, pts[0][1]+4), "0,0", fill=(60, 160, 255))
        d.text((pts[1][0]+4, pts[1][1]+4), "X+", fill=(60, 160, 255))
        d.text((pts[3][0]+4, pts[3][1]+4), "Y+", fill=(60, 160, 255))

    if res and center:
        cx, cy = center
        mec = res.get("min_enclosing_circle")
        circ = res.get("circle_fit")
        if mec:
            d.ellipse([mec[0]-mec[2], mec[1]-mec[2], mec[0]+mec[2], mec[1]+mec[2]], outline=MARK, width=3)
        if circ:
            d.ellipse([circ[0]-circ[2], circ[1]-circ[2], circ[0]+circ[2], circ[1]+circ[2]],
                      outline=(60, 120, 255), width=3)
        arm = 26
        d.line([cx-arm, cy, cx+arm, cy], fill=MARK, width=3)
        d.line([cx, cy-arm, cx, cy+arm], fill=MARK, width=3)
        d.ellipse([cx-5, cy-5, cx+5, cy+5], outline=MARK, width=2)
        d.ellipse([cx-3, cy-3, cx+3, cy+3], fill=MARK)

    _textbox(d, extra, x=12, y=12)
    return img


def _textbox(draw, lines, x, y):
    font = oc.load_font(19)
    pad = 8
    wmax = max((draw.textlength(l, font=font) for l in lines), default=0)
    hh = len(lines) * 27
    draw.rectangle([x, y, x + wmax + pad*2, y + hh], fill=(255, 255, 255))
    yy = y + 4
    for l in lines:
        draw.text((x + pad, yy), l, fill=(180, 0, 0), font=font)
        yy += 27


class MeasureApp:
    def __init__(self, root, cap, calib, H, mtx, dist, detect_w, save_dir):
        self.root = root
        self.cap = cap
        self.calib = calib
        self.H = H
        self.mtx = mtx
        self.dist = dist
        self.detect_w = detect_w
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self._lock = threading.Lock()
        self.latest = None
        self.center = None
        self.res = None
        self.front = None   # 前端显示用图（已应用内参去畸变）
        self.frame_no = 0
        self.running = True
        self.saved = 0

        root.title("橘子底部几何中心 · 第二版（真实毫米坐标）")
        top = tk.Frame(root)
        top.pack(fill="x")
        tk.Button(top, text="保存当前帧 (S)", command=self.save_frame).pack(side="left", padx=4, pady=4)
        tk.Button(top, text="退出 (Q)", command=self.quit).pack(side="left", padx=4, pady=4)
        self.status = tk.Label(root, text="正在启动…", anchor="w", justify="left")
        self.status.pack(fill="x", padx=6)
        self.canvas = tk.Label(root)
        self.canvas.pack()
        root.bind("<s>", lambda e: self.save_frame())
        root.bind("<space>", lambda e: self.save_frame())
        root.bind("<q>", lambda e: self.quit())
        root.bind("<Escape>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.thread.start()
        self._video_loop()

    def _frame_for_display(self, raw):
        if self.mtx is not None:
            return V.undistort(raw, self.mtx, self.dist)
        return raw

    def _detect_loop(self):
        while self.running:
            with self._lock:
                raw = None if self.latest is None else self.latest.copy()
            if raw is not None:
                frame = self._frame_for_display(raw)
                try:
                    res, center, radius = detect_native(frame, self.detect_w)
                except Exception:
                    res, center, radius = None, None, None
                with self._lock:
                    self.center = center
                    self.res = res
                    self.front = frame
            time.sleep(0.02)

    def _render(self, raw):
        with self._lock:
            center = self.center
            res = self.res
            front = self.front
        bgr = raw if front is None else front
        lines = []
        if res and center:
            mm = measure_mm(self.H, center[0], center[1]) if self.H else (None, None)
            lines.append("Center px: (%.1f, %.1f)" % (center[0], center[1]))
            if mm[0] is not None:
                lines.append("X=%.2f mm   Y=%.2f mm" % mm)
                lines.append("|XY|=%.2f mm" % float(np.hypot(mm[0], mm[1])))
        else:
            lines.append("未识别到橘子（把橘子底部放到标定平面中央）")
        return draw(bgr, res, center, None, self.H, self.calib, lines)

    def _video_loop(self):
        if not self.running:
            return
        ok, raw = self.cap.read()
        if ok and raw is not None:
            self.frame_no += 1
            with self._lock:
                self.latest = raw
            img = self._render(raw)
            photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=photo)
            self.canvas.image = photo
            with self._lock:
                center = self.center
            if center and self.H:
                mm = measure_mm(self.H, center[0], center[1])
                self.status.config(text=("已识别  px=(%.1f,%.1f)  mm=(%.2f, %.2f)  | 按 S 保存 / Q 退出"
                                         % (center[0], center[1], mm[0], mm[1])))
            elif center:
                self.status.config(text="已识别 px=(%.1f,%.1f)（未标定，无毫米坐标） 按 S / Q"
                                   % (center[0], center[1]))
            else:
                self.status.config(text="未识别到橘子  按 S / Q")
        self.root.after(30, self._video_loop)

    def save_frame(self):
        with self._lock:
            raw = None if self.latest is None else self.latest.copy()
            center = self.center
            res = self.res
        if raw is None:
            return
        img = self._render(raw)
        fn = os.path.join(self.save_dir, "v2_shot_%03d.png" % self.saved)
        img.save(fn)
        meta = {"index": self.saved, "frame": self.frame_no, "found": bool(res),
                "center_px": list(center) if center else None}
        if center and self.H:
            mm = measure_mm(self.H, center[0], center[1])
            meta["mm"] = {"X_mm": mm[0], "Y_mm": mm[1], "dist_mm": float(np.hypot(mm[0], mm[1]))}
        if res:
            meta["centroid_px"] = list(res["centroid"])
            meta["max_inscribed_px"] = list(res["max_inscribed"])
        jp = os.path.join(self.save_dir, "v2_shot_%03d.json" % self.saved)
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        self.saved += 1
        self.status.config(text="已保存 %s" % (os.path.basename(fn)))

    def quit(self):
        self.running = False
        self.cap.release()
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description="橘子底部几何中心·第二版(毫米坐标)")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--detect-width", type=int, default=480)
    ap.add_argument("--image", default=None, help="对单张照片测量并保存")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--out", default=None, help="--image 的输出图片")
    args = ap.parse_args(argv)

    calib, H, mtx, dist = load_calibration()
    if calib is None:
        print("未找到 calibration.json，请先用 camera_calibrate.py 做平面标定。")
        sys.exit(1)
    print("平面标定: %sx%s mm, undistort=%s" % (calib["width_mm"], calib["height_mm"],
                                               calib["undistort"]))

    if args.image:
        img = Image.open(args.image).convert("RGB")
        raw = np.asarray(img)[:, :, ::-1].copy()
        if calib["undistort"] and mtx is not None:
            raw = V.undistort(raw, mtx, dist)
        res, center, radius = detect_native(raw, args.detect_width or raw.shape[1])
        lines = []
        if res and center:
            mm = measure_mm(H, center[0], center[1])
            lines = ["Center px: (%.1f, %.1f)" % (center[0], center[1]),
                     "X=%.2f mm   Y=%.2f mm" % mm,
                     "|XY|=%.2f mm" % float(np.hypot(mm[0], mm[1]))]
            print("px=(%.1f,%.1f)  mm=(%.2f,%.2f)" % (center[0], center[1], mm[0], mm[1]))
        else:
            lines = ["未识别到橘子"]
            print("未识别到橘子")
        out = draw(raw, res if center else None, center, radius, H, calib, lines)
        outp = args.out or (os.path.splitext(args.image)[0] + "_v2_mm.png")
        out.save(outp)
        print("已保存: %s" % outp)
        with open(os.path.splitext(outp)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump({"image": args.image,
                       "center_px": list(center) if center else None,
                       "mm": {"X_mm": measure_mm(H, center[0], center[1])[0],
                              "Y_mm": measure_mm(H, center[0], center[1])[1]} if center else None},
                      f, ensure_ascii=False, indent=2)
        return

    cap, tag = open_camera(args.index)
    if cap is None:
        print("无法打开摄像头（索引 %d）。" % args.index)
        sys.exit(1)
    save_dir = args.save_dir or os.path.dirname(os.path.abspath(__file__))
    root = tk.Tk()
    MeasureApp(root, cap, calib, H, mtx, dist, args.detect_width, save_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
