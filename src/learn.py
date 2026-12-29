# -*- coding: utf-8 -*-
"""边跑边学：按台面外观记住“中心该往哪修”。

原理：
  - 每次起跳前，把目标台面中心附近裁一小块灰度图做成指纹（大小归一、减均值除方差）；
  - 库里按指纹找同款台面（平均绝对差 < MATCH_TH 认为同款）；
  - 库里记着这块台面的中心修正偏移 off=(dx,dy)：识别出的中心 + off = 瞄准点；
  - 落地后看游戏给的分：
      delta > 1  踩中中心（奖励）→ 保持 off 不动，记一次 hit；
      delta == 1 没踩中（惩罚）→ 落点相对当前块中心偏了 e，说明瞄准点不在真中心上，
                   off 朝 -e 方向小步挪 lr*e（带阻尼、限幅 ±8px），下次同款台面直接用。
  单跳落点本身有 ±3~5px 抖动，所以步长小、并且只认偏离有限的样本，避免越学越歪。
"""
import json
import math
import os
import time

import sys

import cv2
import numpy as np

def _app_base():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


BASE = _app_base()
MEM_PATH = os.path.join(BASE, "log", "center_mem.json")
HALF_W, HALF_H = 24, 18      # 指纹裁图半宽/半高（像素）
FP_COLS, FP_ROWS = 16, 12
MATCH_TH = 12.0              # 指纹彩图像素平均绝对差(0~255) < 这个值才算同款台面（实测不同台面中位 66，同款 <10）
LR = 0.35                    # 每次 +1 学习步长
MAX_OFF = 8.0                # 修正量限幅(px)
MAX_ERR = 22.0               # 落点偏差超过这个的样本不拿来学（多半是量歪/异常）
MAX_ENTRIES = 240

_cache = {"t": 0.0, "entries": None}


def _load():
    if _cache["entries"] is not None and time.time() - _cache["t"] < 2.0:
        return _cache["entries"]
    entries = []
    try:
        if os.path.exists(MEM_PATH):
            d = json.load(open(MEM_PATH, encoding="utf-8"))
            entries = d.get("entries", []) if isinstance(d, dict) else list(d)
    except Exception:
        entries = []
    _cache["entries"] = entries
    _cache["t"] = time.time()
    return entries


def _save(entries):
    try:
        os.makedirs(os.path.dirname(MEM_PATH), exist_ok=True)
        tmp = MEM_PATH + ".tmp"
        json.dump({"entries": entries}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, MEM_PATH)
    except Exception:
        pass
    _cache["entries"] = entries
    _cache["t"] = time.time()


def fingerprint(img, cx, cy):
    """以 (cx,cy) 为中心裁 48x36 的彩色缩略图（12x9），像素 0~255；裁出界返回 None"""
    if img is None:
        return None
    h, w = img.shape[:2]
    x0 = int(round(cx)) - HALF_W
    y0 = int(round(cy)) - HALF_H
    x1, y1 = x0 + 2 * HALF_W, y0 + 2 * HALF_H
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    patch = img[y0:y1, x0:x1]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    small = cv2.resize(patch, (FP_COLS, FP_ROWS), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small.ravel()


def lookup(fp):
    """找同款台面；返回 entry 的浅拷贝（带 idx）或 None"""
    if fp is None:
        return None
    best = None
    for i, ent in enumerate(_load()):
        f = ent.get("fp")
        if not f or len(f) != len(fp):
            continue
        d = float(np.mean(np.abs(fp - np.asarray(f, dtype=np.float32))))
        if best is None or d < best[0]:
            best = (d, i)
    if best is None or best[0] > MATCH_TH:
        return None
    ent = dict(_load()[best[1]])
    ent["idx"] = best[1]
    ent["dist"] = round(best[0], 3)
    return ent


def record(fp, ex, ey, delta, log=None):
    """落地后用得分当老师更新记忆。fp 为起跳前对原始识别中心算的指纹。
    delta==1：没踩中 → off 向 -e 方向挪 LR 步；delta>1：踩中 → 保持不动。"""
    if fp is None or delta is None:
        return None
    try:
        entries = _load()
        ent = lookup(fp)
        if ent is not None:
            i = ent["idx"]
            tgt = entries[i]
        elif delta == 1:
            tgt = {"fp": [round(float(v), 1) for v in fp], "off": [0.0, 0.0], "hit": 0, "miss": 0, "t": ""}
            entries.append(tgt)
            tgt["_new"] = True
        else:
            # 踩中了又不在库里：也记下指纹（off=0），方便以后复用
            tgt = {"fp": [round(float(v), 1) for v in fp], "off": [0.0, 0.0], "hit": 0, "miss": 0, "t": ""}
            entries.append(tgt)
        if delta == 1:
            tgt["miss"] = int(tgt.get("miss", 0)) + 1
            if ex is not None and ey is not None and math.hypot(ex, ey) <= MAX_ERR:
                ox = max(-MAX_OFF, min(MAX_OFF, float(tgt["off"][0]) - LR * float(ex)))
                oy = max(-MAX_OFF, min(MAX_OFF, float(tgt["off"][1]) - LR * float(ey)))
                tgt["off"] = [round(ox, 2), round(oy, 2)]
                tgt["t"] = time.strftime("%H:%M:%S")
                if log:
                    log(f"  🧠 没踩中(+1) → 学会这块台面中心修正 ({ox:+.2f},{oy:+.2f})px（hit {tgt.get('hit',0)} / miss {tgt['miss']}）")
        else:
            tgt["hit"] = int(tgt.get("hit", 0)) + 1
        if len(entries) > MAX_ENTRIES:
            # 只留有修正量或命中多的，别无限膨胀
            entries.sort(key=lambda e: (abs(e.get("off", [0, 0])[0]) + abs(e.get("off", [0, 0])[1]), e.get("hit", 0)), reverse=True)
            entries = entries[:MAX_ENTRIES]
        for e in entries:
            e.pop("_new", None)
        _save(entries)
        return tgt["off"]
    except Exception as e:
        if log:
            log(f"  🧠 记忆更新出错（不影响跳）: {e}")
        return None


def stats():
    es = _load()
    return "entries %d, 有修正的 %d" % (len(es), sum(1 for e in es if abs(e.get("off", [0, 0])[0]) + abs(e.get("off", [0, 0])[1]) > 0.05))
