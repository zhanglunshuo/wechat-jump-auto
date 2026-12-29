# -*- coding: utf-8 -*-
"""微信 PC 版「跳一跳」自动连跳脚本（Windows）

用法：
    python jump.py                 # 开始连跳（默认 30 步上限，断线自动重开）
    python jump.py --rounds 200    # 跳 200 步
    python jump.py --coef 3.45     # 手动指定按压系数 ms/px
    python jump.py --debug         # 每一步保存调试图到 jump/log/

原理：
    1. 截取「跳一跳」窗口画面
    2. 用颜色/形状识别棋子底边中心 和 下一块台面顶面中心
    3. 距离(像素) × 系数(ms/px) = 按住鼠标的时长
    4. 松开后棋子飞出去；落地后根据"落点偏差"自动微调系数
    5. 失败后自动点「再来一局」继续
"""
import argparse
import ctypes
import json
import os
import random
import sys
import time

import cv2
import numpy as np

import detect
import learn
import score as score_reader
import wutil

def _app_base():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


BASE = _app_base()
LOG_DIR = os.path.join(BASE, "log")
CONFIG = os.path.join(BASE, "config.json")
SCREEN_W, SCREEN_H = 1536, 864   # PowerShell 逻辑坐标；物理为 1920x1080

DEFAULT_CFG = {
    "coef": 3.115,         # 斜率 a（ms/px，基准窗口宽 421）：hold = a*d + bias
    "bias": 69.0,          # 截距 b（ms）：按住时间不足这个值小人几乎不动
    "press_x": 210,        # 窗口内按压点（相对窗口像素坐标）
    "press_y": 560,
    "w_ref": 421.0,        # 系数基准窗口宽度
    "land_wait": 1.15,     # 松手后等落地的秒数
    "stay_wait": 0.0,      # 落地后在台面上停留的秒数（吃特殊方块加分，先关掉）
    "input_mode": "msg",   # "msg"=给窗口投递消息（不挪用户鼠标）/ "cursor"=移动光标点击
    "trim_px": 2.2,        # 零偏修正(px)：hold 里先扣掉这么多距离，自动跟踪近期平均偏差
    "err_ema": 2.2,        # 近期带内偏差的指数滑动平均(px)
    "samples": [],         # 校准样本 [d_norm, hold, s_norm]
}


def _res_path(name):
    """打包成 exe 后，随包带的资源在 sys._MEIPASS；源码运行时在 BASE"""
    if getattr(sys, "frozen", False):
        return os.path.join(getattr(sys, "_MEIPASS", BASE), name)
    return os.path.join(BASE, name)


def load_cfg():
    # 打包版第一次运行：把随包带的默认配置(已校好的系数/零偏)复制一份到 exe 旁边当 config.json
    if not os.path.exists(CONFIG) and getattr(sys, "frozen", False):
        try:
            src = _res_path("config_default.json")
            if os.path.exists(src):
                import shutil
                shutil.copyfile(src, CONFIG)
        except Exception:
            pass
    if os.path.exists(CONFIG):
        try:
            cfg = dict(DEFAULT_CFG)
            cfg.update(json.load(open(CONFIG, encoding="utf-8")))
            return cfg
        except Exception:
            pass
    return dict(DEFAULT_CFG)


def save_cfg(cfg):
    jso1 = json.dumps(cfg, ensure_ascii=False, indent=2)
    open(CONFIG, "w", encoding="utf-8").write(jso1)


def phys_rect():
    """返回物理像素窗口矩形 (h, l, t, r, b)，必要时把窗口挪回屏幕内"""
    w = wutil.find_window()
    if not w:
        return None
    h, l, t, r, b = w
    sw = wutil.user32.GetSystemMetrics(0)
    sh = wutil.user32.GetSystemMetrics(1)
    if l < 0 or t < 0 or r > sw or b > sh:
        wutil.user32.SetWindowPos(h, ctypes.c_void_p(-1), 1250, 100, 0, 0, 0x0001 | 0x0004)
        time.sleep(0.35)
        w = wutil.find_window()
        if not w:
            return None
        h, l, t, r, b = w
    return w


def is_game_over_screen(img):
    """失败界面：中间有白色大圆角按钮（再来一局）或黑底排行榜"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.mean() < 150   # 正常游戏背景很亮，失败界面变暗


def find_restart_button(img):
    """在失败/开始界面找白色药丸按钮的圆心，返回 (x, y) 或 None"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    m = ((v > 238) & (s < 30)).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    best = None
    kw = img.shape[1]
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if ww < 130 or hh < 32 or hh > 80 or ww / max(hh, 1) < 2.0:
            continue
        if y < 380 or y > 720:
            continue
        # 『再来一局』『开始游戏』都在水平居中位置；排行榜的『查看群排行』在右下角，不算
        if abs(ce[i][0] - kw / 2.0) > kw * 0.15:
            continue
        if best is None or a > best[0]:
            best = (a, ce[i][0], ce[i][1])
    if best:
        return best[1], best[2]
    return None


def find_back_button(img):
    """排行榜页面左下角的白色圆形返回按钮"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    m = ((v > 245) & (s < 25)).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if 30 <= ww <= 90 and 30 <= hh <= 90 and x < 140 and y > 600:
            return ce[i][0], ce[i][1]
    return None


def find_medallion_button(img):
    """「新纪录」结算页没有白色药丸按钮，只有一个白圈金牌（圆按钮）在下方居中，
    点它同样能重开。返回圆心 (x, y) 或 None"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    m = ((v > 238) & (s < 30)).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    kw = img.shape[1]
    best = None
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if not (68 <= ww <= 104 and 68 <= hh <= 104 and 180 <= a <= 1800):
            continue
        if abs(ce[i][0] - kw / 2.0) > kw * 0.12:
            continue
        if y < 540:
            continue
        if best is None or a > best[0]:
            best = (a, ce[i][0], ce[i][1])
    if best:
        return best[1], best[2]
    return None


# ---------------- 输入方式：窗口消息（不动鼠标） / 移动光标 ----------------
INPUT = {"mode": None, "miss": 0}
_bg_state = "fg"   # 游戏窗口状态: fg=前台 / bg=后台可见 / wait=被遮挡


def click_win(hwnd, l, t, x, y, hold_ms=60.0):
    """在窗口内相对坐标 (x,y) 点一下：msg 模式走窗口消息，系统光标不动"""
    if INPUT["mode"] == "msg":
        wutil.post_click(hwnd, l + x, t + y, hold_ms)
    else:
        wutil.click(l + x, t + y, hold_ms)


def note_input_miss(log, what):
    """窗口消息方式没起作用的降级：连续 2 次没反应 → 退回移动光标的老办法"""
    if INPUT["mode"] != "msg":
        return
    INPUT["miss"] += 1
    if INPUT["miss"] >= 2:
        INPUT["mode"] = "cursor"
        log("⚠ 窗口消息（%s）连续 2 次没反应 → 改用「移动光标」方式" % what)


def screen_locked(hwnd):
    """前台是不是系统锁屏界面（锁屏时截到的全是锁屏，不能当游戏画面处理）"""
    try:
        u = wutil.user32
        fg = u.GetForegroundWindow()
        if fg == hwnd:
            return False
        buf = ctypes.create_unicode_buffer(128)
        u.GetWindowTextW(fg, buf, 128)
        cls = ctypes.create_unicode_buffer(128)
        u.GetClassNameW(fg, cls, 128)
        return ("锁屏" in buf.value) or (cls.value == "Windows.UI.Core.CoreWindow")
    except Exception:
        return False


def recover_ui(h, l, t, r, b, img, log):
    """卡在非游戏界面（排行榜/结算页）时，尝试点回游戏"""
    btn = find_restart_button(img) or find_medallion_button(img)
    if btn:
        log(f"点『再来一局/开始』({btn[0]:.0f},{btn[1]:.0f})")
        click_win(h, l, t, btn[0], btn[1])
        time.sleep(1.4)
        img2 = wutil.grab((l, t, r, b))
        if img2 is not None:
            if is_game_over_screen(img2):
                note_input_miss(log, "点击")
            else:
                INPUT["miss"] = 0
        return True
    dark = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() < 150
    back = find_back_button(img) if dark else None
    if back:
        log(f"排行榜页，点返回 ({back[0]:.0f},{back[1]:.0f})")
        click_win(h, l, t, back[0], back[1])
        time.sleep(1.1)
        return True
    log("等页面动画放完再看")
    time.sleep(1.0)
    return True


def current_block_center(img, pawn):
    """棋子当前踩着的那块台面的顶面中心（用于量落点偏差）"""
    return detect.find_current_block(img, pawn)


CENTER_LIB = os.path.join(LOG_DIR, "center_lib.jsonl")
CENTER_DIR = os.path.join(LOG_DIR, "center_lib")


def relock_center(img2, res2, d, rec, log):
    """得分只涨了 1 分（游戏判定没踩中中心）→ 说明这块台面的“中心”我们锁得不准。
    把这帧里这块台面的顶面连同重新量出来的中心一起存档入库（log/center_lib.jsonl）；
    得分 >1（踩中中心/连击）不调用这里，不动。"""
    try:
        os.makedirs(CENTER_DIR, exist_ok=True)
        p = res2.get("pawn")
        c = detect.find_current_block(img2, p) if p else None
        if c is not None:
            cx, cy = float(c[0]), float(c[1]); src = "重测顶面中心"
        elif p:
            cx, cy = float(p[0]), float(p[1] + 7.7); src = "量不到原中心，暂用落点接触点"
        else:
            return None
        hw, hh = 70, 56
        x0, x1 = max(0, int(cx - hw)), min(img2.shape[1], int(cx + hw))
        y0, y1 = max(0, int(cy - hh)), min(img2.shape[0], int(cy + hh))
        crop = img2[y0:y1, x0:x1]
        n = (len(open(CENTER_LIB, encoding="utf-8").read().splitlines()) + 1) if os.path.exists(CENTER_LIB) else 1
        fn = "c%03d.png" % n
        cv2.imwrite(os.path.join(CENTER_DIR, fn), crop)
        ent = dict(t=time.strftime("%H:%M:%S"), file=fn, d=round(float(d), 1),
                   ex=rec.get("ex"), ey=rec.get("ey"), err=rec.get("err"),
                   center=[round(cx, 1), round(cy, 1)], found=(c is not None),
                   center_rel=[round(cx - x0, 1), round(cy - y0, 1)], size=[int(x1 - x0), int(y1 - y0)])
        with open(CENTER_LIB, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ent, ensure_ascii=False) + "\n")
        log(f"🎯 得分 +1（没踩中中心）→ 重新锁定中心点 [{cx:.1f},{cy:.1f}]（{src}），已入库 center_lib/{fn}")
        return ent
    except Exception as e:
        log(f"重锁中心出错（不影响跳）: {e}")
        return None


CASES_DIR = os.path.join(LOG_DIR, "cases")
_case_no = [0]
PAUSE_FILE = os.path.join(BASE, "control_pause.flag")


def wait_if_paused(log):
    """控制面板点「暂停/停止」会创建 control_pause.flag：两次跳之间在这里等，
    不会出现按着鼠标时被中断。删掉文件（点「继续」）就接着跳。"""
    if not os.path.exists(PAUSE_FILE):
        return False
    log("⏸ 已暂停，等按「继续」")
    while os.path.exists(PAUSE_FILE):
        time.sleep(0.15)
    log("▶ 继续")
    return True


def save_case(img, res, d, err, tag, log, launch=None):
    """遇到“疑似中心量不准”的落点（大偏差/量不到中心），把落点台面裁下来存档，
    同时保留起飞帧/落地帧整图（供事后核对到底是中心算歪还是蓄力被截短）。
    只存图不参与控制，出错不影响跳。"""
    try:
        os.makedirs(CASES_DIR, exist_ok=True)
        p = res.get("pawn")
        if not p:
            return
        cx, cy = int(p[0]), int(p[1])
        H, W = img.shape[:2]
        x0, y0 = max(0, cx - 72), max(0, cy - 86)
        x1, y1 = min(W, cx + 72), min(H, cy + 56)
        crop = img[y0:y1, x0:x1].copy()
        if _case_no[0] == 0:
            _case_no[0] = 1 + max([int(f[5:8]) for f in os.listdir(CASES_DIR) if f.startswith("case_") and f.endswith(".png") and f[5:8].isdigit()] + [0])
        n0 = _case_no[0]
        name = "case_%03d.png" % n0
        _case_no[0] += 1
        cv2.imwrite(os.path.join(CASES_DIR, name), crop)
        try:
            if launch is not None and launch[0] is not None:
                cv2.imwrite(os.path.join(CASES_DIR, "case_%03d_before.png" % n0), detect.debug_draw(launch[0], launch[1]))
            cv2.imwrite(os.path.join(CASES_DIR, "case_%03d_land.png" % n0), detect.debug_draw(img, res))
        except Exception:
            pass
        rec = dict(file=name, tag=tag, d=round(float(d), 1), err=(None if err is None else round(float(err), 1)),
                   t=time.strftime("%H:%M:%S"), pawn_rel=[round(p[0] - x0, 1), round(p[1] - y0, 1)])
        with open(os.path.join(CASES_DIR, "cases.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        log("📥 已存档疑似中心不准的台面: " + name)
    except Exception as e:
        log("存档 case 失败: %s" % e)


anom_streak = 0   # 连续异常（蓄力被截短/量不到中心）的跳数
_lock_log_t = [0.0]


def recalibrate(cfg, log, reason):
    """整千分线重标定：旧样本（上一条 1000 分段的按压特性）清掉，
    让斜率 a 只用新局面重新拟合；零偏 trim / 误差 EMA 归零重新学。
    a 的当前值先保留作为起点，新样本攒够 5 条后会自动换成新拟合值。"""
    n = len(cfg.get("samples", []))
    old_a = cfg["coef"]
    old_trim = float(cfg.get("trim_px", 0.0))
    cfg["samples"] = []
    cfg["trim_px"] = 0.0
    cfg["err_ema"] = 0.0
    save_cfg(cfg)
    log(f"🧭 {reason} → 重新校正参数：清掉旧样本 {n} 条，a 从 {old_a:.3f} 重新拟合，零偏 {old_trim:+.1f}px 归零重学")


def check_score(cfg, img, log):
    """读左上角分数并记录；分数每跨过一条整千分线（1000/2000/...）就重标定一次参数。
    读数认不准（None）就跳过，不瞎猜、也不影响跳。"""
    try:
        sc = score_reader.read_score(img)
    except Exception:
        sc = None
    if sc is None:
        return None
    if cfg.get("score") != sc:
        cfg["score"] = int(sc)
        log(f"分数 {sc}")
    line = (int(sc) // 1000) * 1000
    mark = int(cfg.get("score_mark", 0) or 0)
    if line >= 1000 and line > mark:
        cfg["score_mark"] = line
        recalibrate(cfg, log, f"分数到 {sc}（跨过 {line} 分线）")
    else:
        save_cfg(cfg)
    return sc


def _locked_log(log):
    """锁屏时每隔一阵提示一次，别刷屏"""
    if time.time() - _lock_log_t[0] > 45:
        _lock_log_t[0] = time.time()
        log("⏸ 电脑锁屏了：现在截到的画面全是锁屏，跳不了。解锁后自动接着跳")


def jump_once(cfg, log, shot_prefix=""):
    """跳一次，返回 True 成功 / False 失败 / None 无法识别"""
    global anom_streak
    w = phys_rect()
    if not w:
        log("找不到跳一跳窗口")
        return None
    h, l, t, r, b = w
    if screen_locked(h):
        _locked_log(log)
        time.sleep(2.0)
        return None
    img = wutil.grab((l, t, r, b))
    if img is None:          # 锁屏时系统不让截屏
        _locked_log(log)
        time.sleep(1.5)
        return None
    # 先看是不是结算/排行榜界面（整体偏暗），别把上面的文字当成棋子去跳
    # 注意：对局里的白色圆桌/白色方块会被 find_back_button 误认，所以只有画面变暗才当非对局页
    if is_game_over_screen(img):
        recover_ui(h, l, t, r, b, img, log)
        return False
    res = detect.analyze(img)
    d = detect.distance(res)
    if not d or d > 340 or d < 40:
        if find_restart_button(img) or find_medallion_button(img):
            recover_ui(h, l, t, r, b, img, log)
            return False
        if d is None:
            log("没认出正常对局画面（既没棋子也没台面）")
        else:
            log(f"距离异常 {d:.0f}px，当作异常画面处理")
        return None

    # 复核：隔 0.12s 再抓一帧，棋子/目标/距离要基本一致才跳。
    # 防止画面还在动画、或者某帧误检把距离认错，导致莫名其妙乱跳。
    time.sleep(0.12)
    img_b = wutil.grab((l, t, r, b))
    if img_b is None:
        _locked_log(log)
        time.sleep(1.5)
        return None
    res_b = detect.analyze(img_b)
    d_b = detect.distance(res_b)
    if (not d_b or abs(d_b - d) > 4
            or abs(res_b["pawn"][0] - res["pawn"][0]) > 5
            or abs(res_b["target"][0] - res["target"][0]) > 5
            or abs(res_b["target"][1] - res["target"][1]) > 5):
        log(f"画面不稳定/识别不一致（{d:.0f}px vs {d_b if d_b is None else round(d_b,1)}），这轮先不跳")
        return None
    res, img, d = res_b, img_b, d_b

    # 🧠 边跑边学-记忆中心：这块台面以前遇到过、并且 +1 学过修正量的话，直接拿来修瞄准点
    mem_fp = None
    try:
        mem_fp = learn.fingerprint(img, res["target"][0], res["target"][1])
        e0 = learn.lookup(mem_fp) if mem_fp is not None else None
        if e0 is not None:
            ox, oy = float(e0["off"][0]), float(e0["off"][1])
            if abs(ox) > 0.05 or abs(oy) > 0.05:
                res["target"] = (res["target"][0] + ox, res["target"][1] + oy)
                d = detect.distance(res)
                log(f"  🧠 命中记忆台面（相似 {e0['dist']}）→ 中心修正 ({ox:+.1f},{oy:+.1f})px，距离 {d:.1f}px")
    except Exception as e:
        log(f"记忆中心查询出错（不影响跳）: {e}")

    scale = cfg["w_ref"] / float(r - l)
    coef_eff = cfg["coef"] * scale
    trim = float(cfg.get("trim_px", 0.0))
    hold = (d - trim) * coef_eff + cfg["bias"]
    hold = max(110.0, min(hold, 1600.0))
    log(f"距离 {d:6.1f}px 按住 {hold:5.1f}ms (系数 {coef_eff:.3f} 截距 {cfg['bias']:.0f}, 零偏 {trim:+.1f}px, 窗口宽 {r-l})")
    prev_score = cfg.get("score")
    land_vec = None
    if shot_prefix:
        cv2.imwrite(os.path.join(LOG_DIR, f"{shot_prefix}_before.png"), detect.debug_draw(img, res))

    # ★ 起跳前探一下游戏进程卡不卡（WM_NULL 往返延迟）。
    #   09:58 那串飞短（-13.5 → -20.2 → 只飞出 63% 摔死）就是游戏线程一阵卡顿：
    #   按下消息被晚处理、抬起照常，蓄力被吃掉一截。窗口响应不流畅就先不按，等它缓过来。
    # ★ 游戏窗口被别的窗口盖住/切到后台时（例如 11:39:57 开了波点音乐），
    #   小游戏的帧循环会被节流，蓄力只算得进一部分：11:40:45 那跳 187px 按住 667ms 只飞了约 1/3 摔了。
    #   起跳前确认游戏窗口在前台；不在就拉回前台（不动鼠标），拉不回来这轮先不跳。
    global _bg_state
    try:
        u = wutil.user32
        if u.GetForegroundWindow() != h:
            # 用户要求：游戏窗口只要切到后台就立即锁定不跳（后台时小程序会把蓄力截短，容易摔）
            if _bg_state != 'lock':
                log("🔒 游戏窗口切到后台 → 已锁定，停止跳跃；切回游戏窗口后自动解锁继续")
                _bg_state = 'lock'
            time.sleep(0.8)
            return None
        else:
            if _bg_state == 'lock':
                log("🖥 游戏窗口回到前台 → 解锁，继续跳")
            _bg_state = 'fg'
    except Exception as e:
        log(f"前台检查出错（不影响跳）: {e}")

    if not wutil.wait_responsive(h, max_wait=1.6):
        log("⚠ 游戏窗口响应慢（疑似卡顿），这轮先不跳，等它缓过来")
        time.sleep(0.6)
        return None

    if INPUT["mode"] == "msg":
        # 不碰系统鼠标：直接把按下/抬起消息投给游戏窗口
        actual = wutil.post_press_hold(h, l + cfg["press_x"], t + cfg["press_y"], hold)
    else:
        # 老办法：移动光标去按。起跳前确认游戏窗口在前台
        try:
            hw = wutil.find_window()
            if hw and wutil.user32.GetForegroundWindow() != hw[0]:
                log("游戏窗口不在前台，先切回来再按")
                wutil.focus(hw[0])
                time.sleep(0.15)
        except Exception:
            pass
        actual = wutil.press_hold(l + cfg["press_x"], t + cfg["press_y"], hold)
    time.sleep(cfg["land_wait"])

    img2 = wutil.grab((l, t, r, b))
    for _ in range(4):                 # 刚跳完那一下如果正好锁屏/黑屏，稍等再截
        if img2 is not None:
            break
        time.sleep(0.5)
        img2 = wutil.grab((l, t, r, b))
    if img2 is None:
        _locked_log(log)
        return None
    res2 = detect.analyze(img2)
    if not res2["pawn"]:
        # 可能是失败界面（或动画未结束）
        time.sleep(0.8)
        img2 = wutil.grab((l, t, r, b))
        if img2 is None:
            _locked_log(log)
            return None
        res2 = detect.analyze(img2)
        if not res2["pawn"]:
            if screen_locked(h):          # 正好锁屏了才截不到棋子，不算“这跳失败”，更不能算输入没生效
                _locked_log(log)
                return None
            log("落地后看不到棋子 → 这跳失败了")
            note_input_miss(log, "按压")
            return False

    # 用落点相对新台面中心的偏差校准线性模型
    c = current_block_center(img2, res2["pawn"])
    if c:
        ux = (res["target"][0] - res["pawn"][0]) / d
        uy = (res["target"][1] - res["pawn"][1]) / d
        ex = res2["pawn"][0] - c[0]
        # 棋子检测锚点（bbox 底边往上 0.38 身高）比真正脚底接触点高约 7.7px：
        # 53 次真踩中中心(连击)的落点 ey 均值 ≈ -7.7，所以量落点偏差时把锚点下移 7.7px 才是真正落点
        ey = res2["pawn"][1] - c[1] + 7.7
        err = ex * ux + ey * uy        # >0 跳远了，<0 跳近了
        perp = -ex * uy + ey * ux      # 垂直于起跳方向的横向偏差
        land_vec = (ex, ey, perp, ux, uy)
        if abs(err) <= 12:   # 只有落得准的跳才进校准；偏差大的多半是落点中心量歪了，别用来带参数
            log(f"落点偏差 {err:+.1f}px" + (" ◎中心" if abs(err) <= 6 else "") + f" (实测按住 {actual:.1f}ms)")
            # 零偏自校准：斜率 a 只能修“差多少按多少”，修不了固定的偏大/偏小。
            # 用近期带内偏差的滑动平均当成固定偏置，直接从距离里扣掉（等价于 bias 自动微调）。
            # 单跳落点本身有 ±3~4px 抖动，所以 EMA 增益压低(0.05)、留 0.8px 死区，
            # 只追“持续偏一边”的均值，不去追单跳噪声（否则 trim 跟着抖、越修越偏）。
            ema = 0.05 * err + 0.95 * float(cfg.get("err_ema", err))
            cfg["err_ema"] = round(ema, 2)
            old_trim = float(cfg.get("trim_px", 0.0))
            if abs(ema) > 0.8:
                # 增量修正在现有零偏上加减（原来直接写成 = ema-0.8，每次只抵到死区边缘、追不干净；
                # 而且 ema 掉进 ±0.8 带内时会被清成 0，把刚校好的零偏又丢了）
                step = ema - (0.8 if ema > 0 else -0.8)
                new_trim = round(max(-9.0, min(9.0, old_trim + step)), 2)
            else:
                new_trim = old_trim   # 带内保持不动
            if abs(new_trim - old_trim) >= 0.3:
                log(f"  零偏修正 {old_trim:+.1f}px → {new_trim:+.1f}px（近期平均偏差 {ema:+.1f}px）")
            cfg["trim_px"] = new_trim
            _add_sample(cfg, d * scale, actual, (d + err) * scale, log)
            anom_streak = 0
        else:
            log(f"落点偏差 {err:+.1f}px（超过 12px 校准门槛，不记入校准；再确认有没有掉下去）(实测按住 {actual:.1f}ms)")
            save_case(img2, res2, d, err, "big_err", log, launch=(img, res))
            img3 = wutil.grab((l, t, r, b))
            if img3 is None:
                _locked_log(log)
                return None
            if is_game_over_screen(img3) or find_restart_button(img3) or find_medallion_button(img3):
                recover_ui(h, l, t, r, b, img3, log)
                return False
            # 大偏差 = 那一阵游戏蓄力被截短/卡了：先歇一下，等它恢复再跳
            anom_streak += 1
            wait = min(3.6, 1.2 * anom_streak)
            log(f"⚠ 蓄力异常（连续第 {anom_streak} 跳）→ 先歇 {wait:.1f}s 让卡顿过去再跳")
            time.sleep(wait)
    else:
        # 先分辨到底是“真摔了”（结算页已经出来）还是“落地了但认不出中心”
        img3 = wutil.grab((l, t, r, b))
        if img3 is None:
            _locked_log(log)
            return None
        if is_game_over_screen(img3) or find_restart_button(img3) or find_medallion_button(img3):
            log("△ 落地后认不到台面中心，且已经出现结算页 → 判定没收住/摔了，不记成量不准")
            if shot_prefix:
                cv2.imwrite(os.path.join(LOG_DIR, f"{shot_prefix}_after.png"), detect.debug_draw(img2, res2))
            recover_ui(h, l, t, r, b, img3, log)
            return False
        log(f"△ 落地成功但量不到台面中心 (实测按住 {actual:.1f}ms)")
        save_case(img2, res2, d, None, "no_center", log, launch=(img, res))
        if shot_prefix:
            cv2.imwrite(os.path.join(LOG_DIR, f"{shot_prefix}_after.png"), detect.debug_draw(img2, res2))
        anom_streak += 1
        wait = min(2.4, 0.8 * anom_streak)
        log(f"⚠ 落点量不准（连续第 {anom_streak} 跳）→ 歇 {wait:.1f}s 再跳")
        time.sleep(wait)

    # 读一下左上角分数：记录 + 每到整千分线重新校正一次参数
    try:
        check_score(cfg, img2, log)
    except Exception as e:
        log(f"读分数出错（不影响跳）: {e}")

    # 记录每跳的落点向量 (ex, ey, 横偏) 和这跳实际涨了多少分：
    # +1 = 没踩到中心；+2/+4/+6... = 踩中中心且连击。用来反推游戏真正的“中心”在哪。
    try:
        if land_vec is not None:
            sc_now = cfg.get("score")
            delta = (int(sc_now) - int(prev_score)) if (sc_now is not None and prev_score is not None) else None
            rec = dict(t=time.strftime("%H:%M:%S"), d=round(float(d), 1), ex=round(land_vec[0], 1), ey=round(land_vec[1], 1),
                       perp=round(land_vec[2], 1), err=round(land_vec[0] * land_vec[3] + land_vec[1] * land_vec[4], 1), delta=delta)
            with open(os.path.join(LOG_DIR, "land_log.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"  落点向量 ex={land_vec[0]:+.1f} ey={land_vec[1]:+.1f} 横偏 {land_vec[2]:+.1f}px" + (f" 得分 +{delta}" if delta is not None and delta > 0 else ""))
            if mem_fp is not None and c is not None and delta is not None:
                # 得分当老师：+1 没踩中 → 把这块台面的中心修正学一点；>1 踩中 → 保持不动
                try:
                    learn.record(mem_fp, rec["ex"], rec["ey"], delta, log)
                except Exception as e:
                    log(f"记忆更新出错（不影响跳）: {e}")
            if delta == 1:
                # 第一次加分只有 1 → 游戏判定没踩中中心：重新锁定这块台面的中心并入库
                save_case(img2, res2, d, rec["err"], "miss_center", log, launch=(img, res))
                relock_center(img2, res2, d, rec, log)
                if rec["err"] is not None and abs(rec["err"]) > 12:
                    t_old = float(cfg.get("trim_px", 0.0))
                    nudge = max(-3.0, min(3.0, 0.3 * rec["err"]))
                    t_new = round(max(-9.0, min(9.0, t_old + nudge)), 2)
                    cfg["trim_px"] = t_new
                    save_cfg(cfg)
                    log(f"  得分确认没踩中 + 偏差 {rec['err']:+.1f}px 超门槛 → 零偏微调 {t_old:+.1f}→{t_new:+.1f}px")
            # delta > 1 = 踩中中心（连击），什么都不用做
    except Exception as e:
        log(f"记落点向量出错（不影响跳）: {e}")

    # 在台面上多停一会儿：特殊方块（音乐盒/便利店/井盖等）停留会额外加分
    if cfg.get("stay_wait", 0) > 0:
        time.sleep(cfg["stay_wait"])
    return True


def _add_sample(cfg, d_n, hold, s_n, log, cap=40):
    """记录 (距离, 按住时长) → 实际飞行距离，重新拟合按压模型。

    模型：s = k*(hold - T0)，T0=40ms 是“按下后几乎不动”的死区时间（固定），
    只拟合斜率 k 一个参数。之前用 a、b 两个自由参数去拟合，
    两者强相关（同一个直线的不同写法），最近样本一集中在某个距离段，
    a 和 b 就会互相拉扯着漂（a 3.3~3.7、b 12~60 来回跳），
    短距离那几跳就会少按 20~30ms 掉下去。固定 T0 后只剩一个参数，不再漂。
    """
    samples = cfg.setdefault("samples", [])
    samples.append([round(d_n, 2), round(hold, 2), round(s_n, 2)])
    del samples[:-cap]
    T0 = 40.0
    if len(samples) < 5:
        save_cfg(cfg)
        return
    arr = np.array(samples, dtype=float)
    h, s = arr[:, 1], arr[:, 2]
    wt = 0.93 ** np.arange(len(arr) - 1, -1, -1)   # 越新的样本权重越大
    keep = np.ones(len(arr), bool)
    k = None
    for _ in range(2):
        hp = h[keep] - T0
        if keep.sum() < 4 or (hp * hp).sum() <= 0:
            break
        k = float((wt[keep] * hp * s[keep]).sum() / (wt[keep] * hp * hp).sum())
        res = np.abs(s - k * (h - T0))
        keep = res < max(12.0, 2.2 * res[keep].std())
    if k is None or keep.sum() < 4 or not (0.20 < k < 0.50):
        save_cfg(cfg)
        return
    a_new = 1.0 / k
    old_a = cfg["coef"]
    cfg["coef"] = a_new
    cfg["bias"] = T0
    log(f"  校准: a {old_a:.3f}→{cfg['coef']:.3f}  b→{T0:.0f}  (n={int(keep.sum())})")
    save_cfg(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30, help="最多跳多少次（失败重开也算一步）")
    ap.add_argument("--coef", type=float, default=None, help="覆盖 config 里的按压系数")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    cfg = load_cfg()
    INPUT["mode"] = cfg.get("input_mode", "msg")
    INPUT["miss"] = 0
    if args.coef:
        cfg["coef"] = args.coef
        save_cfg(cfg)

    w = phys_rect()
    if not w:
        print("没找到『跳一跳』窗口，先把微信小游戏打开")
        return 1
    h, l, t, r, b = w
    wutil.user32.SetForegroundWindow(h)
    time.sleep(0.2)

    logf = os.path.join(LOG_DIR, time.strftime("run_%m%d_%H%M%S.log"))
    lines = []

    def log(msg):
        s = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(s, flush=True)
        lines.append(s)
        open(logf, "a", encoding="utf-8").write(s + "\n")

    ok, fail, idle, step = 0, 0, 0, 0
    log("输入方式: %s | 零偏 %+.1fpx | a=%.3f bias=%.0f" % (
        "窗口消息(不动鼠标)" if INPUT["mode"] == "msg" else "移动光标",
        float(cfg.get("trim_px", 0.0)), cfg["coef"], cfg["bias"]))
    while (args.rounds <= 0 or step < args.rounds) and (args.rounds <= 0 or idle < 80):
        wait_if_paused(log)
        prefix = f"s{step:03d}" if args.debug else ""
        try:
            r = jump_once(cfg, log, prefix)
        except Exception as e:
            # 任何意外（窗口没了/截屏失败/识别库抛错）都别让整个脚本挂掉，记一笔接着等
            log(f"⚠ 这一跳出错没跳成: {type(e).__name__}: {e}")
            time.sleep(1.2)
            r = None
        if r is True:
            ok += 1
            step += 1
            idle = 0
        elif r is False:
            fail += 1
            idle += 1
            time.sleep(0.4)
        else:
            idle += 1
            time.sleep(0.7)
        time.sleep(0.12)

    log(f"结束：成功 {ok} 次，失败重开 {fail} 次")
    return 0


if __name__ == "__main__":
    sys.exit(main())