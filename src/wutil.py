# -*- coding: utf-8 -*-
"""Windows 窗口/鼠标辅助：查找"跳一跳"窗口、截图、按住/点击"""
import ctypes
import ctypes.wintypes as wt
import time
import numpy as np
import cv2
from PIL import ImageGrab

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    ctypes.windll.user32.SetProcessDPIAware()

user32 = ctypes.windll.user32
TITLE = "跳一跳"

EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
user32.GetWindowTextW.argtypes = [wt.HWND, ctypes.c_wchar_p, ctypes.c_int]
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]


def find_window(title=TITLE):
    found = []

    def cb(h, l):
        if not user32.IsWindowVisible(h):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(h, buf, 256)
        if buf.value == title:
            r = wt.RECT()
            user32.GetWindowRect(h, ctypes.byref(r))
            found.append((h, r.left, r.top, r.right, r.bottom))
            return False
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if not found:
        return None
    h, l, t, r, b = found[0]
    if l <= -30000 or t <= -30000:      # 被最小化了：恢复出来
        user32.ShowWindow(h, 9)         # SW_RESTORE
        time.sleep(0.35)
        user32.SetForegroundWindow(h)
        time.sleep(0.2)
        rc = wt.RECT()
        user32.GetWindowRect(h, ctypes.byref(rc))
        return (h, rc.left, rc.top, rc.right, rc.bottom)
    return found[0]


def focus(h):
    user32.SetWindowPos(h, wt.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002)  # TOPMOST, 不改大小位置
    user32.SetForegroundWindow(h)
    time.sleep(0.25)


def grab(rect):
    """截窗口区域。锁屏时系统不让截屏（PIL 抛 OSError），这里返回 None 交给调用方处理"""
    l, t, r, b = rect
    try:
        img = ImageGrab.grab(bbox=(l, t, r, b), all_screens=True)
    except Exception:
        return None
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def click(x, y, hold_ms=60):
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.08)
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # 左键按下
    time.sleep(hold_ms / 1000.0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # 左键抬起


def press_hold(x, y, hold_ms):
    """在 (x,y) 按住鼠标 hold_ms 毫秒后松开（跳一跳的蓄力）
    用 sleep(hold-8ms) + mouse_up：实测比"自旋精确计时"落点更稳（±1~2px vs ±4px）"""
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.03)
    import time as _t
    _t0 = _t.perf_counter()
    user32.mouse_event(0x0002, 0, 0, 0, 0)   # 左键按下
    time.sleep(max(0, hold_ms - 8) / 1000.0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)   # 左键抬起
    return (_t.perf_counter() - _t0) * 1000.0   # 真实按住时长（排查“蓄力被吞”用）


# ---------------- 后台输入：不碰系统鼠标，直接给窗口投递消息 ----------------
# 老办法（SetCursorPos + mouse_event）会把用户的光标挪走，用户自己一动鼠标还可能把
# 蓄力搅乱。下面这组用 PostMessage 把 WM_LBUTTONDOWN / WM_LBUTTONUP 直接塞给游戏窗口，
# 系统光标完全不动，用户鼠标在哪儿、动不动都和游戏无关。
# 屏幕坐标 (sx, sy) 传进来，函数内部自己换算成该窗口的客户区坐标。
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202


def _client_lparam(hwnd, sx, sy):
    pt = wt.POINT(int(sx), int(sy))
    user32.ScreenToClient(hwnd, ctypes.byref(pt))
    return ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)


def post_click(hwnd, sx, sy, hold_ms=60.0):
    """后台点一下（按下 hold_ms 后抬起），光标不动"""
    lp = _client_lparam(hwnd, sx, sy)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, 1, lp)
    time.sleep(max(0.0, hold_ms) / 1000.0)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)


def post_press_hold(hwnd, sx, sy, hold_ms):
    """后台按住 hold_ms 毫秒后松开（跳一跳的蓄力），光标不动。
    返回从“发出按下”到“发出抬起”的时长(ms)。"""
    lp = _client_lparam(hwnd, sx, sy)
    t0 = time.perf_counter()
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, 1, lp)
    time.sleep(max(0.0, hold_ms - 2.0) / 1000.0)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lp)
    return (time.perf_counter() - t0) * 1000.0

def ping_latency(hwnd, timeout_ms=300):
    """给窗口投一个 WM_NULL 空消息、测它处理这消息花了多久（ms）。
    正常 ~1ms；游戏进程卡住/忙时这个值会飙到几十到几百毫秒，超时返回 9999。"""
    try:
        res = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        ok = user32.SendMessageTimeoutW(hwnd, 0, 0, 0, 2, timeout_ms, ctypes.byref(res))
        dt = (time.perf_counter() - t0) * 1000.0
        return dt if ok else 9999.0
    except Exception:
        return 9999.0


def wait_responsive(hwnd, max_wait=1.6, good_ms=12.0, need=3):
    """等游戏窗口消息响应恢复流畅：连续 need 次 ping 都 <= good_ms 才算过；
    超过 max_wait 还没缓过来就返回 False（这轮先别跳，免得蓄力被截短）。"""
    t_end = time.time() + max_wait
    streak = 0
    while True:
        lat = ping_latency(hwnd)
        if lat <= good_ms:
            streak += 1
            if streak >= need:
                return True
        else:
            streak = 0
        if time.time() >= t_end:
            return False
        time.sleep(0.04)


# ---------------- 后台可见判断 / 置顶（不抢焦点） ----------------
user32.WindowFromPoint.argtypes = [wt.POINT]
user32.WindowFromPoint.restype = wt.HWND
user32.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
user32.GetAncestor.restype = wt.HWND
GA_ROOT = 2


def set_topmost(hwnd, on=True):
    """把窗口钉在最上层（不激活、不改位置大小）"""
    try:
        user32.SetWindowPos(hwnd, wt.HWND(-1 if on else -2), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
        return True
    except Exception:
        return False


def is_uncovered(hwnd):
    """窗口没最小化、可见，而且没有被别的窗口盖住（抽 3 个点看最上面是谁）"""
    try:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return False
        rc = wt.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rc))
        w = rc.right - rc.left
        hh = rc.bottom - rc.top
        for fx, fy in ((0.5, 0.5), (0.3, 0.3), (0.7, 0.7)):
            pt = wt.POINT(int(rc.left + w * fx), int(rc.top + hh * fy))
            top = user32.WindowFromPoint(pt)
            if user32.GetAncestor(top, GA_ROOT) != hwnd:
                return False
        return True
    except Exception:
        return False
