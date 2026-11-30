# -*- coding: utf-8 -*-
"""相机标定 & 像素->毫米 映射的公共库（第二版）。

两种标定：
  1) 内参标定（棋盘格）: fx,fy,cx,cy + 畸变系数，用于去畸变，提升精度（可选）。
  2) 平面标定（参考矩形四角 + 物理尺寸 mm）: 得到单应矩阵 H，把像素(u,v)映射到
     工作平面上的毫米坐标 (X,Y)。X 向右、Y 向下（与画面一致），原点=参考矩形左上角。
"""

import json
import os

import cv2
import numpy as np


# ---------------- 通用读写 ---------------- #
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------- 内参：去畸变 ---------------- #
def load_intrinsics(path):
    d = load_json(path)
    return np.array(d["mtx"], dtype=np.float64), np.array(d["dist"], dtype=np.float64)


def undistort(bgr, mtx, dist):
    """对一帧做去畸变；alpha=1 保留全部视野，避免裁边。"""
    h, w = bgr.shape[:2]
    newmtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    return cv2.undistort(bgr, mtx, dist, None, newmtx)


# ---------------- 平面标定：单应矩阵 ---------------- #
def build_homography(src_px, width_mm, height_mm):
    """src_px: 4 个像素点 [[x,y]*4]，顺序必须是 左上,右上,右下,左下。
    返回 3x3 矩阵 H：把像素(u,v) 映射到 平面毫米坐标。"""
    src = np.array(src_px, dtype=np.float32)
    dst = np.array([[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return H


def px_to_mm(H, u, v):
    """用单应 H 把像素 (u,v) 映射成毫米坐标 (X,Y)。"""
    p = H @ np.array([float(u), float(v), 1.0])
    if p[2] == 0:
        return (0.0, 0.0)
    return (float(p[0] / p[2]), float(p[1] / p[2]))


def save_plane_calib(path, H, src_px, width_mm, height_mm, image_w, image_h, undistort):
    save_json(path, {
        "type": "plane_homography",
        "H": np.asarray(H, dtype=np.float64).reshape(3, 3).tolist(),
        "src_px": [[float(p[0]), float(p[1])] for p in src_px],
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
        "image_w": int(image_w),
        "image_h": int(image_h),
        "undistort": bool(undistort),
        "origin": "reference rect top-left corner, X right, Y down",
    })


def load_plane_calib(path):
    d = load_json(path)
    H = np.array(d["H"], dtype=np.float64).reshape(3, 3)
    return d, H


# ---------------- 棋盘格内参标定 ---------------- #
CHESS_COLS, CHESS_ROWS = 9, 6  # 内角点数（黑白格交错）


def detect_board(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(
        gray, (CHESS_COLS, CHESS_ROWS),
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return ret, corners


def make_object_points(square_mm):
    objp = np.zeros((CHESS_COLS * CHESS_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESS_COLS, 0:CHESS_ROWS].T.reshape(-1, 2) * square_mm
    return objp


def calibrate_intrinsics(objpoints, imgpoints, img_size):
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None)
    return ret, mtx, dist
