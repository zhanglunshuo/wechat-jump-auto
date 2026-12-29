# -*- coding: utf-8 -*-
"""打包入口：双击 exe = 控制面板；面板拉起子进程时带 --worker 走 jump.main()；
--selftest 只做自检（写 selftest.txt 后退出），不碰游戏窗口。"""
import io
import os
import sys


def _app_base():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


if "--selftest" in sys.argv:
    out = []
    try:
        base = _app_base()
        out.append("base=%s" % base)
        out.append("frozen=%s" % bool(getattr(sys, "frozen", False)))
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        r.destroy()
        out.append("tk=OK")
        import numpy as np
        import jump
        cfg = jump.load_cfg()
        out.append("cfg bias=%s coef=%s samples=%d" % (cfg.get("bias"), cfg.get("coef"), len(cfg.get("samples", []))))
        out.append("logdir=%s" % jump.LOG_DIR)
        import score
        tpl = score._load()
        out.append("score_tpl keys=%d" % len(tpl))
        import detect
        r0 = detect.analyze(np.zeros((828, 448, 3), np.uint8))
        out.append("detect=%s" % (r0,))
        import learn
        fp = learn.fingerprint(np.full((100, 100, 3), 200, np.uint8), 50, 50)
        out.append("fp=%s" % (None if fp is None else fp.shape,))
        import wutil
        out.append("wutil=OK")
        out.append("ALL OK")
    except Exception:
        import traceback
        out.append("FAIL\n" + traceback.format_exc())
    try:
        open(os.path.join(_app_base(), "selftest.txt"), "w", encoding="utf-8").write("\n".join(out))
    except Exception:
        pass
    sys.exit(0)

if "--worker" in sys.argv:
    sys.argv.remove("--worker")
    base = _app_base()
    try:
        os.makedirs(os.path.join(base, "log"), exist_ok=True)
        p = os.path.join(base, "log", "ui_console.txt")
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    except OSError:
        pass
    try:
        sys.stdout = io.TextIOWrapper(os.fdopen(1, "wb", closefd=False), encoding="utf-8",
                                      errors="replace", line_buffering=True)
        sys.stderr = sys.stdout
    except Exception:
        pass
    import jump
    sys.exit(jump.main())

import jump_ui
jump_ui.main()