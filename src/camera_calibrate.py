#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机标定工具（第二版）

两种标定：
  [平面标定] 点击画面中参考矩形的 4 个角（左上、右上、右下、左下），输入它的宽/高(mm)，
             生成 像素->毫米 的单应矩阵，保存 calibration.json（之后给识别程序用）。
  [内参标定] 用棋盘格(9x6 内角)采集多角度视图，标定相机内参与畸变，保存 intrinsics.json。

操作：窗口里点按钮；平面标定时直接在画面上按顺序点四点；内参标定时移动棋盘，
      状态提示“检测到棋盘”后按【采集角点】。退出用【退出】。
"""

import os
import sys
import threading
import time
import tkinter as tk
from tkinter import simpledialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_calib as V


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


class CalibApp:
    def __init__(self, root, cap, out_dir, index):
        self.root = root
        self.cap = cap
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        self._lock = threading.Lock()
        self.latest = None
        self.frame_no = 0
        self.running = True

        self.mode = "idle"          # idle / plane / chess
        self.points = []            # 平面标定点击的像素点
        self.calib_frame = None     # 用于平面标定点击的帧（已根据需要去畸变）
        self.intrinsics = None      # (mtx, dist) 或 None
        self.square_mm = None
        self.chess_views = []       # (objp, corners)
        self.board = None           # 每帧检测到的棋盘 (ret, corners)
        self.overlay_lines = []     # 标定完成后要画的参考四边形

        self.calib_path = os.path.join(out_dir, "calibration.json")
        self.intr_path = os.path.join(out_dir, "intrinsics.json")
        # 若已有标定，自动加载内参用于一致去畸变
        if os.path.exists(self.intr_path):
            try:
                self.intrinsics = V.load_intrinsics(self.intr_path)
                print("已加载内参 intrinsics.json")
            except Exception:
                self.intrinsics = None

        root.title("相机标定 · 橘子识别第二版")
        top = tk.Frame(root)
        top.pack(fill="x")
        tk.Button(top, text="平面标定(四角)", command=self.start_plane).pack(side="left", padx=4, pady=4)
        tk.Button(top, text="内参标定(棋盘)", command=self.start_chess).pack(side="left", padx=4, pady=4)
        tk.Button(top, text="采集角点", command=self.capture_chess).pack(side="left", padx=4, pady=4)
        tk.Button(top, text="退出", command=self.quit).pack(side="left", padx=4, pady=4)
        self.status = tk.Label(root, text="就绪。请先做平面标定。", anchor="w", justify="left")
        self.status.pack(fill="x", padx=6)
        self.canvas = tk.Label(root)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        self._video_loop()

    def _capture_loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self.latest = frame
                    self.frame_no += 1
            time.sleep(0.03)

    def _get_frame(self):
        with self._lock:
            return None if self.latest is None else self.latest.copy(), self.frame_no

    def _video_loop(self):
        if not self.running:
            return
        f, n = self._get_frame()
        if f is not None:
            if self.mode == "chess":
                self._update_board(f)
            img = self._render(f)
            photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=photo)
            self.canvas.image = photo
            self.canvas.config(width=img.width, height=img.height)
        self.root.after(30, self._video_loop)

    def _update_board(self, f):
        try:
            ret, corners = V.detect_board(f)
        except Exception:
            ret, corners = False, None
        with self._lock:
            self.board = (ret, corners)
        if self.mode == "chess":
            if ret:
                self.status.config(text="检测到棋盘，可以点【采集角点】（已采 %d 个视图）"
                                   % len(self.chess_views))
            else:
                self.status.config(text="未检测到棋盘：请把 9×6 内角的整块棋盘完整放入画面")

    def _render(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        d = ImageDraw.Draw(img)
        # 棋盘角点
        if self.mode == "chess" and self.board and self.board[0]:
            for c in self.board[1].reshape(-1, 2):
                d.ellipse([c[0]-3, c[1]-3, c[0]+3, c[1]+3], fill=(0, 255, 0))
        # 平面标定点击的点 & 四边形
        if self.mode == "plane" and self.calib_frame is not None:
            for i, (x, y) in enumerate(self.points):
                d.ellipse([x-5, y-5, x+5, y+5], outline=(255, 0, 0), width=2)
                d.text((x+6, y-6), "%d" % (i+1), fill=(255, 0, 0))
            if len(self.points) == 4:
                xs = [p[0] for p in self.points] + [self.points[0][0]]
                ys = [p[1] for p in self.points] + [self.points[0][1]]
                d.line(list(zip(xs, ys)), fill=(255, 0, 0), width=2)
        # 已保存的标定四边形（在测量模式下也画出来，方便对位置）
        if self.overlay_lines and (self.mode in ("idle", "plane")):
            d.line(self.overlay_lines, fill=(0, 120, 255), width=2)
        return img

    # ---------------- 平面标定 ---------------- #
    def start_plane(self):
        if self.mode == "plane":
            self.status.config(text="已处于平面标定：请按顺序点击 左上→右上→右下→左下。")
            return
        f, _ = self._get_frame()
        if f is None:
            messagebox.showinfo("提示", "还没有画面。")
            return
        if self.intrinsics is not None:
            self.calib_frame = V.undistort(f, *self.intrinsics)
            usr = "内参已加载：请在【去畸变后】的画面点击四角。"
        else:
            self.calib_frame = f
            usr = "未做内参标定（畸变未去除），在原始画面点击四角。"
        self.mode = "plane"
        self.points = []
        self.status.config(text="平面标定：%s 顺序=左上→右上→右下→左下" % usr)

    def on_click(self, event):
        if self.mode != "plane" or self.calib_frame is None:
            return
        # event.x/y 与画布像素一致（画布尺寸=图像尺寸）
        self.points.append((event.x, event.y))
        self.status.config(text="已点 %d/4：%s" % (len(self.points), self.points))
        if len(self.points) == 4:
            self._finish_plane()

    def _finish_plane(self):
        wmm = simpledialog.askfloat("参考矩形宽度", "参考矩形实际宽度 (mm)：", parent=self.root, minvalue=1)
        hmm = simpledialog.askfloat("参考矩形高度", "参考矩形实际高度 (mm)：", parent=self.root, minvalue=1)
        if not wmm or not hmm:
            self.status.config(text="未输入尺寸，取消本次标定。请重新点击四点。")
            self.points = []
            self.mode = "idle"
            return
        try:
            Hm = V.build_homography(self.points, wmm, hmm)
        except Exception as e:
            messagebox.showerror("错误", "计算单应失败：%s" % e)
            self.points = []
            self.mode = "idle"
            return
        h, w = self.calib_frame.shape[:2]
        V.save_plane_calib(self.calib_path, Hm, self.points, wmm, hmm, w, h,
                           self.intrinsics is not None)
        # 校验回投影
        errs = [V.px_to_mm(Hm, x, y) for (x, y) in self.points]
        ref = [(0, 0), (wmm, 0), (wmm, hmm), (0, hmm)]
        dev = max(np.hypot(e[0]-r[0], e[1]-r[1]) for e, r in zip(errs, ref))
        # 参考四边形（绘制用，含首尾闭合）
        xs = [p[0] for p in self.points] + [self.points[0][0]]
        ys = [p[1] for p in self.points] + [self.points[0][1]]
        self.overlay_lines = list(zip(xs, ys))
        self.mode = "idle"
        self.status.config(text=("平面标定完成！已保存 %s （回投影最大偏差 %.2f mm）"
                                 % (self.calib_path, dev)))
        messagebox.showinfo("完成", "平面标定完成\n保存到: %s\n回投影最大偏差: %.2f mm"
                            % (self.calib_path, dev))

    # ---------------- 内参标定 ---------------- #
    def start_chess(self):
        if not self.square_mm:
            sm = simpledialog.askfloat("棋盘格尺寸", "棋盘格小方格边长 (mm)：", parent=self.root, minvalue=1)
            if not sm:
                return
            self.square_mm = sm
        self.mode = "chess"
        self.chess_views = []
        self.status.config(text=("内参标定：请在画面里移动/倾斜棋盘（保持角点可见），"
                                 "状态出现「检测到棋盘」后点【采集角点】。需至少 8 个角度。"))

    def capture_chess(self):
        if self.mode != "chess":
            return
        ret, corners = self.board if self.board else (False, None)
        if not ret:
            self.status.config(text="当前未检测到棋盘，请把整个棋盘完整放进画面再试。")
            return
        objp = V.make_object_points(self.square_mm)
        self.chess_views.append((objp, corners))
        n = len(self.chess_views)
        self.status.config(text="已采集视图 %d 个（建议转角度/倾角，≥8）。" % n)
        if n >= 8:
            try:
                frame, _ = self._get_frame()
                if frame is None:
                    raise RuntimeError("无法读取当前画面尺寸")
                img_h, img_w = frame.shape[:2]
                rms, mtx, dist = V.calibrate_intrinsics(
                    [p for p, _ in self.chess_views], [c for _, c in self.chess_views],
                    (img_w, img_h))
                V.save_json(self.intr_path, {"mtx": mtx.tolist(), "dist": dist.tolist(),
                                             "rms": float(rms), "square_mm": self.square_mm,
                                             "image_w": img_w, "image_h": img_h})
                self.intrinsics = (mtx, dist)
                self.status.config(text="内参标定完成！RMS=%.3f 已保存 %s" % (rms, self.intr_path))
                messagebox.showinfo("完成", "内参标定完成\nRMS=%.3f\n已保存 %s" % (rms, self.intr_path))
                self.mode = "idle"
            except Exception as e:
                messagebox.showerror("错误", "内参标定失败：%s" % e)

    def quit(self):
        self.running = False
        self.cap.release()
        self.root.destroy()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="相机标定工具")
    ap.add_argument("--index", type=int, default=0, help="摄像头索引")
    ap.add_argument("--out-dir", default=None, help="保存目录")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    cap, tag = open_camera(args.index)
    if cap is None:
        print("无法打开摄像头（索引 %d）。" % args.index)
        sys.exit(1)
    print("摄像头后端:", tag)
    root = tk.Tk()
    CalibApp(root, cap, out_dir, args.index)
    root.mainloop()
    print("标定程序已退出。配置文件在:", out_dir)


if __name__ == "__main__":
    main()
