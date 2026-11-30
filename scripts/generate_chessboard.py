#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成一张可打印的棋盘标定板（9x6 内角，即 10x7 格子）。

用法：python 生成棋盘.py --square 25 --out chessboard.png
说明：程序里内角数固定取 9x6；请按提示的方格边长(mm)实际打印，并在标定时输入该边长。
"""

import argparse
from PIL import Image, ImageDraw


def make_board(square_mm, cols=10, rows=7, margin_cells=2, dpi=300):
    # 每个方格在图片里的像素（足够清晰），用 dpi 让实际打印尺寸对得上
    px = 220  # 每个方格像素
    m = margin_cells * px
    w = cols * px + 2 * m
    h = rows * px + 2 * m
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0 = m + c * px
                y0 = m + r * px
                d.rectangle([x0, y0, x0 + px, y0 + px], fill="black")
    # 打印尺寸（inch = mm/25.4）
    inch_w = (cols * square_mm) / 25.4
    inch_h = (rows * square_mm) / 25.4
    img.save(_out, dpi=(dpi, dpi))
    print("棋盘已保存: %s" % _out)
    print("黑色区域实际尺寸: %.1f x %.1f mm (%.2f x %.2f in)" %
          (cols * square_mm, rows * square_mm, inch_w, inch_h))
    print("打印时请按 100%% 缩放，量一下边长核对（应为 %d mm）。" % square_mm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--square", type=float, default=25.0, help="方格边长 mm")
    ap.add_argument("--out", default="chessboard.png")
    args = ap.parse_args()
    _out = args.out
    make_board(args.square)
