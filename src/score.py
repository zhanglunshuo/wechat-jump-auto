# -*- coding: utf-8 -*-
"""读「跳一跳」左上角的分数（块状像素字体）。

分数画在窗口内固定位置：第 i 位数字占 x = 58 + 32*i 起、28px 宽、y 138~170（32px 高），
深灰色块字（灰度 < 110）。字模从已经人工核对过的截图里裁出来聚类，存成 score_tpl.npz。
用法：
    from score import read_score
    n = read_score(img)      # int 或 None（认不出来就返回 None，不瞎猜）
"""
import os

import cv2
import numpy as np

import sys

BASE = os.path.dirname(os.path.abspath(__file__))
if getattr(sys, "frozen", False):
    TPL_PATH = os.path.join(getattr(sys, "_MEIPASS", BASE), "score_tpl.npz")
else:
    TPL_PATH = os.path.join(BASE, "score_tpl.npz")

X0, PITCH, CW = 58, 32, 28
Y0, CH = 138, 32
GRAY_TH = 110

_tpl = None


def _load():
    global _tpl
    if _tpl is None:
        z = np.load(TPL_PATH)
        _tpl = {int(k[1:]): [z[k][i] for i in range(z[k].shape[0])] for k in z.files}
    return _tpl


def cell_mask(img, i):
    """第 i 位数字的 28x32 布尔掩码（True=字迹）"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    x = X0 + PITCH * i
    c = g[Y0:Y0 + CH, x:x + CW]
    if c.shape != (CH, CW):
        return None
    return c < GRAY_TH


def _shift(m, dx, dy):
    out = np.zeros_like(m)
    h, w = m.shape
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = m[ys0:ys1, xs0:xs1]
    return out


def match(mask):
    """返回 (digit, iou)；iou 小于 0.78 时 digit=None（不硬猜）"""
    tpl = _load()
    best = (None, 0.0)
    for d, variants in tpl.items():
        for t in variants:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    mm = _shift(mask, dx, dy)
                    inter = np.logical_and(mm, t).sum()
                    if inter == 0:
                        continue
                    union = np.logical_or(mm, t).sum()
                    iou = inter / float(union)
                    if iou > best[1]:
                        best = (d, iou)
    if best[1] < 0.78:
        return None, best[1]
    return best[0], best[1]


def read_score(img):
    """读取分数；第一格没字迹 → 0；任何一位认不准 → None"""
    digits = []
    for i in range(6):
        m = cell_mask(img, i)
        if m is None:
            break
        if m.sum() < 20:          # 没字迹：数字到这里结束
            break
        d, iou = match(m)
        if d is None:
            return None
        digits.append(str(d))
    if not digits:
        return 0 if (cell_mask(img, 0) is not None and cell_mask(img, 0).sum() < 20) else None
    return int("".join(digits))