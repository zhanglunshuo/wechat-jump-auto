# -*- coding: utf-8 -*-
"""「跳一跳」自动连跳 · 控制面板（tkinter）

按钮：▶ 开始 / ⏸ 暂停 / ▶ 继续 / ⏹ 停止
- 开始：启动 jump.py 子进程（日志写到 log/ui_console.txt）
- 暂停：创建 control_pause.flag，jump.py 在两次跳之间停下来（不会按着鼠标时被打断）
- 继续：删掉 flag 接着跳；如果暂停期间改过 jump.py / detect.py / wutil.py，
        会自动重启脚本加载新代码
- 停止：先暂停、再结束子进程

用法：pythonw jump_ui.py            （手动点开始）
      pythonw jump_ui.py --autostart （窗口出来后自动开始）
"""
import os
import re
import subprocess
import sys
import time
import tkinter as tk

def _app_base():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


BASE = _app_base()
FROZEN = bool(getattr(sys, "frozen", False))
LOG_DIR = os.path.join(BASE, "log")
CONSOLE = os.path.join(LOG_DIR, "ui_console.txt")
PAUSE = os.path.join(BASE, "control_pause.flag")
CODE_FILES = ["jump.py", "detect.py", "wutil.py"]
RUN_ARGS = ["-u", "jump.py", "--rounds", "0", "--debug"]

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# 清理日志时根目录里要保留的截图（之前发给用户看过的面板截图）
KEEP_ROOT_PNG = {"ui_shot_paused.png", "ui_shot_running2.png"}


def clean_logs(keep_runs=3):
    """清理日志/调试截图：
      log\\s*.png（逐跳调试图）、bg_*.txt、ui_shot*/ui_crop/dbg_*、
      旧的 run_*.log（保留最新 keep_runs 个）、根目录手工调试留下的 *.png。
    保留：log\\cases\\（大偏差标本）、log\\ui_console.txt（当前面板日志）、代码和配置。
    返回 (删除文件数, 释放字节数)。"""
    n, freed = 0, 0

    def _rm(p):
        nonlocal n, freed
        try:
            sz = os.path.getsize(p)
            os.remove(p)
            n += 1
            freed += sz
        except OSError:
            pass

    if os.path.isdir(LOG_DIR):
        runs = []
        for fn in os.listdir(LOG_DIR):
            p = os.path.join(LOG_DIR, fn)
            if not os.path.isfile(p) or fn == "ui_console.txt":
                continue
            if fn.startswith("run_") and fn.endswith(".log"):
                runs.append(p)
                continue
            if fn.endswith(".png") and fn.startswith("s"):
                _rm(p)
                continue
            if fn.startswith(("bg_", "ui_shot", "dbg_")) or fn == "ui_crop.png":
                _rm(p)
        runs.sort(key=lambda q: os.path.getmtime(q), reverse=True)
        for p in runs[max(0, keep_runs):]:
            _rm(p)
    try:
        for fn in os.listdir(BASE):
            p = os.path.join(BASE, fn)
            if os.path.isfile(p) and fn.lower().endswith(".png") and fn not in KEEP_ROOT_PNG:
                _rm(p)
    except OSError:
        pass
    return n, freed

BG = "#191b22"
PANEL = "#242733"
FG = "#e9eaee"
MUTED = "#9aa1b2"
GREEN = "#4ade80"
AMBER = "#fbbf24"
RED = "#f87171"
BLUE = "#60a5fa"

RE_ERR = re.compile(r"落点偏差\s*([+-]?\d+(?:\.\d+)?)px")
RE_COEF = re.compile(r"校准:\s*a\s*([\d.]+)→([\d.]+)")
RE_DIST = re.compile(r"距离\s*([\d.]+)px\s*按住\s*([\d.]+)ms")
RE_SCORE = re.compile(r"\]\s*分数\s*(\d+)")


class App:
    def __init__(self, root, autostart=False):
        self.root = root
        self.proc = None
        self.state = "idle"        # idle / running / pausing / paused / stopped / exited
        self.console_pos = 0
        self.code_sig = None
        self.log_lines = []

        self.jumps = 0
        self.center = 0
        self.near = 0
        self.big = 0
        self.nocenter = 0
        self.errs = []             # 落点偏差（量得准的那些）
        self.last_err = None
        self.last_tag = ""
        self.coef = None
        self.dist = None
        self.hold = None
        self.restarts = 0
        self.score = None
        self.marks = []            # 整千分线重标定记录

        root.title("跳一跳 · 自动连跳面板")
        root.configure(bg=BG)
        root.geometry("440x640+390+95")
        root.minsize(400, 520)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build()
        root.after(200, self._poll)
        if autostart:
            root.after(900, self.start)

    # ---------------- UI ----------------
    def _build(self):
        pad = dict(padx=14)
        tk.Label(self.root, text="跳一跳 · 自动连跳面板", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w", pady=(12, 0), **pad)
        self.lb_state = tk.Label(self.root, text="⚪ 未开始", bg=BG, fg=MUTED,
                                 font=("Microsoft YaHei UI", 17, "bold"))
        self.lb_state.pack(anchor="w", pady=(6, 2), **pad)
        self.lb_hint = tk.Label(self.root, text="先打开微信「跳一跳」，再点「开始」", bg=BG, fg=MUTED,
                                font=("Microsoft YaHei UI", 9))
        self.lb_hint.pack(anchor="w", **pad)

        card = tk.Frame(self.root, bg=PANEL, highlightthickness=0)
        card.pack(fill="x", pady=(10, 6), **pad)
        self.lb_stat1 = tk.Label(card, text="已跳 0 · ◎中心 0 · 微偏 0 · 大偏差 0 · △无量 0",
                                 bg=PANEL, fg=FG, font=("Microsoft YaHei UI", 10), anchor="w")
        self.lb_stat1.pack(fill="x", padx=12, pady=(8, 2))
        self.lb_stat2 = tk.Label(card, text="最近落点：—     近20跳平均|偏差|：—",
                                 bg=PANEL, fg=FG, font=("Microsoft YaHei UI", 10), anchor="w")
        self.lb_stat2.pack(fill="x", padx=12, pady=2)
        self.lb_stat3 = tk.Label(card, text="系数 a=— · 距离 — · 按住 —",
                                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 9), anchor="w")
        self.lb_stat3.pack(fill="x", padx=12, pady=(0, 8))

        btns = tk.Frame(self.root, bg=BG)
        btns.pack(fill="x", pady=(4, 8), **pad)
        for c in range(4):
            btns.grid_columnconfigure(c, weight=1, uniform="b")
        self.b_start = self._btn(btns, "▶ 开始", GREEN, self.start, 0)
        self.b_pause = self._btn(btns, "暂停", AMBER, self.pause, 1)
        self.b_resume = self._btn(btns, "▶ 继续", BLUE, self.resume, 2)
        self.b_stop = self._btn(btns, "停止", RED, self.stop, 3)
        self.b_clean = tk.Button(btns, text="🧹 清理日志（逐跳截图 + 旧运行日志）", command=self.clean,
                                 bg=PANEL, fg=MUTED, activebackground="#323644", activeforeground=FG,
                                 relief="flat", bd=0, cursor="hand2", font=("Microsoft YaHei UI", 9),
                                 pady=6, highlightthickness=0)
        self.b_clean.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))

        frame = tk.Frame(self.root, bg=BG)
        frame.pack(fill="both", expand=True, pady=(0, 6), **pad)
        self.txt = tk.Text(frame, bg="#101218", fg="#cfd3dc", insertbackground=FG,
                           relief="flat", wrap="word", height=16,
                           font=("Consolas", 9), padx=8, pady=6, state="disabled")
        sb = tk.Scrollbar(frame, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.tag_config("ok", foreground=GREEN)
        self.txt.tag_config("bad", foreground=RED)
        self.txt.tag_config("warn", foreground=AMBER)
        self.txt.tag_config("dim", foreground=MUTED)

        self.lb_foot = tk.Label(self.root, text="日志：log\\ui_console.txt", bg=BG, fg="#5d6472",
                                font=("Consolas", 8), anchor="w")
        self.lb_foot.pack(fill="x", pady=(0, 6), **pad)
        self._refresh_buttons()

    def _btn(self, parent, text, color, cmd, col):
        b = tk.Button(parent, text=text, command=cmd, bg=PANEL, fg=color, activebackground="#323644",
                      activeforeground=color, relief="flat", bd=0, cursor="hand2",
                      font=("Microsoft YaHei UI", 11, "bold"), padx=4, pady=9,
                      disabledforeground="#4a4f5c", highlightthickness=0)
        b.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 4, 0))
        return b

    def _refresh_buttons(self):
        alive = self._alive()
        self.b_start.configure(state="normal" if not alive else "disabled")
        self.b_pause.configure(state="normal" if (alive and self.state == "running") else "disabled")
        self.b_resume.configure(state="normal" if (alive and self.state in ("paused", "pausing")) or self.state in ("stopped", "exited") else "disabled")
        if self.state in ("stopped", "exited") and not alive:
            self.b_resume.configure(state="disabled")
        self.b_stop.configure(state="normal" if alive else "disabled")

    # ---------------- 进程控制 ----------------
    def _alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _sig(self):
        out = []
        for f in CODE_FILES:
            p = os.path.join(BASE, f)
            try:
                out.append((f, os.path.getmtime(p), os.path.getsize(p)))
            except OSError:
                out.append((f, 0, 0))
        return out

    def _append(self, text, tag=None):
        self.txt.configure(state="normal")
        self.txt.insert("end", text + "\n", tag or ())
        if int(self.txt.index("end-1c").split(".")[0]) > 600:
            self.txt.delete("1.0", "100.0")
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def _reset_stats(self):
        self.jumps = self.center = self.near = self.big = self.nocenter = self.restarts = 0
        self.errs = []
        self.last_err = None
        self.last_tag = ""
        self.coef = None
        self.dist = None
        self.hold = None
        self.score = None
        self.marks = []

    def clean(self):
        """按钮：立刻清理一次旧日志/截图"""
        n, freed = clean_logs()
        self._append("—— 🧹 已清理日志：删除 %d 个文件，释放 %.1f MB（保留 cases 标本与当前日志）——"
                     % (n, freed / 1048576.0), "dim")
        self.lb_foot.configure(text="已清理 %d 个文件 · 释放 %.1f MB · 日志：log\\ui_console.txt"
                               % (n, freed / 1048576.0))

    def start(self):
        if self._alive():
            return
        os.makedirs(LOG_DIR, exist_ok=True)
        try:
            _n, _mb = clean_logs()
            self._auto_clean_note = "（启动前自动清理 %d 个旧日志/截图，释放 %.1f MB）" % (_n, _mb / 1048576.0)
        except Exception:
            self._auto_clean_note = ""
        try:
            if os.path.exists(PAUSE):
                os.remove(PAUSE)
        except OSError:
            pass
        self._reset_stats()
        open(CONSOLE, "w", encoding="utf-8").close()
        self.console_pos = 0
        self.code_sig = self._sig()
        out = open(CONSOLE, "ab")
        try:
            cmd = ([sys.executable, "--worker", "--rounds", "0", "--debug"]
                   if FROZEN else [sys.executable] + RUN_ARGS)
            self.proc = subprocess.Popen(cmd, cwd=BASE, stdout=out,
                                         stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
        except Exception as e:
            self._append("启动失败: %s" % e, "bad")
            return
        finally:
            out.close()
        if getattr(self, "_auto_clean_note", ""):
            self._append(self._auto_clean_note, "dim")
            self._auto_clean_note = ""
        self.state = "running"
        self._set_state("▶ 运行中", GREEN, "正在自动跳；要改代码先点「暂停」")
        self._refresh_buttons()

    def pause(self):
        if not self._alive() or self.state != "running":
            return
        open(PAUSE, "w").close()
        self.state = "pausing"
        self._set_state("⏸ 暂停中…", AMBER, "等这一跳落地就停住（不会按着鼠标不放）")
        self._refresh_buttons()

    def resume(self):
        if not self._alive():
            return
        if self.state not in ("paused", "pausing"):
            return
        if self._sig() != self.code_sig:
            # 暂停期间改过代码 → 重启脚本，加载最新 detect.py / jump.py
            self._append("—— 检测到代码有更新，重启脚本加载新版本 ——", "warn")
            self._terminate(grace=0.1)
            self.start()
            return
        try:
            os.remove(PAUSE)
        except OSError:
            pass
        self.state = "running"
        self._set_state("▶ 运行中", GREEN, "正在自动跳；要改代码先点「暂停」")
        self._refresh_buttons()

    def stop(self):
        if not self._alive():
            return
        try:
            open(PAUSE, "w").close()
        except OSError:
            pass
        t0 = time.time()
        while self._alive() and time.time() - t0 < 3.5:
            self._pump_console()
            if self.state == "paused":
                break
            time.sleep(0.1)
        self._terminate(grace=1.2)
        try:
            if os.path.exists(PAUSE):
                os.remove(PAUSE)
        except OSError:
            pass
        self.state = "stopped"
        self._set_state("⏹ 已停止", MUTED, "改完代码后点「开始」重新跑")
        self._refresh_buttons()

    def _terminate(self, grace=1.5):
        p = self.proc
        if p is None:
            return
        if p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            t0 = time.time()
            while p.poll() is None and time.time() - t0 < grace:
                time.sleep(0.05)
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    pass
        self.proc = None

    def on_close(self):
        if self._alive():
            try:
                open(PAUSE, "w").close()
            except OSError:
                pass
            t0 = time.time()
            while self._alive() and time.time() - t0 < 3.0 and self.state != "paused":
                self._pump_console()
                time.sleep(0.1)
            self._terminate(grace=1.0)
        try:
            if os.path.exists(PAUSE):
                os.remove(PAUSE)
        except OSError:
            pass
        self.root.destroy()

    # ---------------- 日志/状态刷新 ----------------
    def _set_state(self, text, color, hint=""):
        self.lb_state.configure(text=text, fg=color)
        self.lb_hint.configure(text=hint)

    def _pump_console(self):
        try:
            size = os.path.getsize(CONSOLE)
        except OSError:
            size = 0
        if size < self.console_pos:
            self.console_pos = 0
        if size <= self.console_pos:
            return
        try:
            with open(CONSOLE, "r", encoding="utf-8", errors="ignore") as f:
                f.seek(self.console_pos)
                data = f.read()
                self.console_pos = f.tell()
        except OSError:
            return
        for ln in data.splitlines():
            self._consume(ln)

    def _consume(self, ln):
        if not ln.strip():
            return
        tag = None
        color_hint = None
        if "◎中心" in ln:
            self.jumps += 1
            self.center += 1
            m = RE_ERR.search(ln)
            if m:
                v = float(m.group(1))
                self.last_err, self.last_tag = v, "◎中心"
                self.errs.append(v)
            color_hint = "ok"
        elif "超过 12px" in ln:
            self.jumps += 1
            self.big += 1
            m = RE_ERR.search(ln)
            if m:
                self.last_err, self.last_tag = float(m.group(1)), "大偏差"
            color_hint = "bad"
        elif "落点偏差" in ln:
            self.jumps += 1
            self.near += 1
            m = RE_ERR.search(ln)
            if m:
                v = float(m.group(1))
                self.last_err, self.last_tag = v, "微偏"
                self.errs.append(v)
        elif "△" in ln:
            self.nocenter += 1
            color_hint = "warn"
        elif "⏸ 已暂停" in ln:
            if self.state in ("pausing", "running"):
                self.state = "paused"
                self._set_state("⏸ 已暂停", AMBER, "可以改代码了；改完点「继续」会自动重启加载")
                self._refresh_buttons()
        elif "▶ 继续" in ln:
            if self.state == "paused":
                self.state = "running"
                self._set_state("▶ 运行中", GREEN, "正在自动跳；要改代码先点「暂停」")
                self._refresh_buttons()
        elif "再来一局" in ln or "开始游戏" in ln:
            self.restarts += 1
        m = RE_COEF.search(ln)
        if m:
            self.coef = m.group(2)
        m = RE_SCORE.search(ln)
        if m:
            self.score = int(m.group(1))
        m = RE_DIST.search(ln)
        if m:
            self.dist, self.hold = float(m.group(1)), float(m.group(2))
        if "🧭" in ln:
            mm = re.search(r"跨过\s*(\d+)\s*分线", ln)
            if mm:
                self.marks.append(int(mm.group(1)))
        if any(k in ln for k in ("⚠", "失败", "没认出", "看不到", "存档", "重启", "代码有更新", "🧭")):
            tag = color_hint or "warn"
        elif color_hint:
            tag = color_hint
        elif "距离" in ln:
            tag = "dim"
        self.log_lines.append((ln, tag))
        self._append(ln, tag)

    def _refresh_stats(self):
        self.lb_stat1.configure(text="已跳 %d · ◎中心 %d · 微偏 %d · 大偏差 %d · △无量 %d"
                                % (self.jumps, self.center, self.near, self.big, self.nocenter))
        if self.last_err is None:
            last = "—"
        else:
            last = "%+.1fpx %s" % (self.last_err, self.last_tag)
        if self.errs:
            tail = self.errs[-20:]
            avg = sum(abs(x) for x in tail) / len(tail)
            avg_s = "%.1fpx" % avg
        else:
            avg_s = "—"
        self.lb_stat2.configure(text="最近落点：%s     近20跳平均|偏差|：%s" % (last, avg_s))
        sc = ("%d 分" % self.score) if self.score is not None else "—"
        extra = (" · 已重标定 " + "/".join(str(x) for x in self.marks)) if self.marks else ""
        self.lb_stat3.configure(text="分数 %s%s · 系数 a=%s · 距离 %s · 按住 %s" % (
            sc, extra,
            self.coef or "—",
            ("%.0fpx" % self.dist) if self.dist else "—",
            ("%.0fms" % self.hold) if self.hold else "—"))

    def _poll(self):
        try:
            self._pump_console()
            if self.proc is not None and self.proc.poll() is not None and self.state in ("running", "pausing", "paused"):
                code = self.proc.returncode
                self.state = "exited"
                self._append("—— 脚本进程已退出（返回码 %s）——" % code, "bad")
                self._set_state("⚠ 脚本已退出", RED, "点「开始」重新启动；看下面日志找原因")
                self._refresh_buttons()
            self._refresh_stats()
            # 运行中每分钟看一次：逐跳截图攒太多了就自动清一回
            self._poll_n = getattr(self, "_poll_n", 0) + 1
            if self._poll_n % 240 == 0 and self._alive():
                try:
                    cnt = sum(1 for f in os.listdir(LOG_DIR) if f.startswith("s") and f.endswith(".png"))
                except OSError:
                    cnt = 0
                if cnt > 600:
                    n, freed = clean_logs()
                    self._append("—— 自动清理日志：删除 %d 个文件，释放 %.1f MB ——" % (n, freed / 1048576.0), "dim")
        except Exception:
            pass
        self.root.after(250, self._poll)


def main():
    root = tk.Tk()
    App(root, autostart="--autostart" in sys.argv)
    root.mainloop()


if __name__ == "__main__":
    main()
