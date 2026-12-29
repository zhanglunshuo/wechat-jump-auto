# -*- coding: utf-8 -*-
"""跳一跳画面识别：找出棋子落点、下一块目标台面中心。适配 PC 微信小游戏窗口（约 421x779）。"""
import cv2
import numpy as np

INNER_TOP = 75      # 标题栏以下才是游戏画面
INNER_BOTTOM = 20
INNER_SIDE = 10
MIN_AREA = 900      # 台面最小像素面积
MIN_W = 45
MIN_H = 18


def _inner(h, w):
    m = np.zeros((h, w), bool)
    m[INNER_TOP:h - INNER_BOTTOM, INNER_SIDE:w - INNER_SIDE] = True
    return m


def find_pawn(img, hsv=None, inner=None):
    """棋子：深蓝紫色竖立小人。返回 (cx, base_y, bbox)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    inner = _inner(*img.shape[:2]) if inner is None else inner
    m = (H >= 100) & (H <= 155) & (S > 30) & (V < 115) & inner
    n, lab, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    best = None
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 100 or hh < 8:
            continue
        # 棋子是个竖着的小人：宽 20~64、高 30~96（446 宽窗口下约 30x54），太宽/太高的不是棋子
        if ww > 64 or hh > 96 or hh < ww * 0.9:
            continue
        if best is None or a > best[4]:
            best = (x, y, ww, hh, a)
    if best is None:
        return None
    x, y, ww, hh, a = best
    return (x + ww / 2.0, y + hh, (int(x), int(y), int(x + ww), int(y + hh)))


def _top_center(comp):
    """台面顶面（菱形/椭圆）的中心：用连通域最左、最右两点的横坐标中点当 x，
    两点靠上的 y 的平均当 y。比亮度质心稳，棋子挡住中间也不会把中心带偏。
    另：同色方块紧挨着时两块会粘成一个连通域（下沿凭空变宽），那时只取上半截菱形来算。"""
    ys, xs = np.nonzero(comp)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    # 逐行左右边界，找“下沿突然外扩”（和本块贴合的同色邻居）的位置
    y_cut = y_max
    rows = [y for y in np.unique(ys) if y <= y_min + 90]
    lft, rgt = [], []
    for y in rows:
        r = xs[ys == y]
        if r.size == 0:
            continue
        lft.append(int(r.min()))
        rgt.append(int(r.max()))
    n = len(rows)
    if n > 16:
        base = range(3, min(14, n - 1))
        dr = [rgt[i + 1] - rgt[i] for i in base]
        dl = [lft[i + 1] - lft[i] for i in base]
        mdr = float(np.median(dr))
        mdl = float(np.median(dl))
        if mdr > 0.3 or mdl < -0.3:
            for i in range(min(14, n - 1), n - 1):
                if (mdr > 0.3 and (rgt[i + 1] - rgt[i]) > 1.9 * mdr + 2) or (mdl < -0.3 and (lft[i + 1] - lft[i]) < 1.9 * mdl - 2):
                    y_cut = rows[i]
                    break
    if y_cut < y_max:
        keep = ys <= y_cut
        ys, xs = ys[keep], xs[keep]
        x_min, x_max = int(xs.min()), int(xs.max())
        y_max = int(ys.max())

    w_img = comp.shape[1]
    # 台面被画面左右边缘裁掉一截时（下一块贴着窗口边），(最左+最右)/2 会偏向可见的一侧
    # （例：00:24 那块白方块右角被裁，bbox 中心 362，真实菱形中心 374，差 12px）。
    # 菱形/椭圆的顶角就在对称轴上：被裁时改用“最顶几行的中点 x”作 cx，cy 仍取 (最高+最低)/2。
    if x_min <= INNER_SIDE + 1 or x_max >= w_img - 1 - INNER_SIDE - 1:
        top_rows = [y for y in np.unique(ys) if y <= y_min + 4]
        xs_top = [xs[ys == y] for y in top_rows]
        if xs_top:
            cx = float(np.mean([(int(r.min()) + int(r.max())) / 2.0 for r in xs_top if r.size]))
            return cx, (y_min + y_max) / 2.0

    yl = float(ys[xs <= x_min + 1].min())
    yr = float(ys[xs >= x_max - 1].min())
    return (x_min + x_max) / 2.0, (yl + yr) / 2.0


def _row_bg(img):
    """逐行背景色（地板是竖直渐变时，单一平均色对不上中间的过渡色）。
    每行取量化后出现最多的颜色当这一行的背景参考色，返回 (h,3) 数组。"""
    h, w = img.shape[:2]
    out = np.zeros((h, 3), dtype=float)
    x0, x1 = INNER_SIDE + 8, w - INNER_SIDE - 8
    for y in range(h):
        row = img[y, x0:x1].reshape(-1, 3)
        q = (row // 8).astype(np.int32)
        code = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
        u, cnt = np.unique(code, return_counts=True)
        out[y] = row[code == u[cnt.argmax()]].astype(float).mean(axis=0)
    return out


def _sat_masks(H, S, inner, smin=45):
    """彩色台面的掩码：按 色相桶 × 饱和度高低 两层切分。
    两层都要：黄色方块在黄色背景上时，色相一样但饱和度差一大截（158 vs 60），
    只按色相切会和背景粘成一个大连通域导致方块消失。"""
    satm = (S > smin) & inner
    hb = (H // 16).astype(int)
    out = []
    for lo, hi in ((smin, 110), (110, 256)):
        part = satm & (S >= lo) & (S < hi)
        for b in np.unique(hb[part]):
            out.append(part & (hb == b))
    return out


def _bg_color(img):
    """整幅画面里占面积最大的颜色（就是地板/背景色）。小图量化后取众数。"""
    sm = img[::4, ::4].reshape(-1, 3)
    q = (sm // 8).astype(np.int32)
    code = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    u, cnt = np.unique(code, return_counts=True)
    m = code == u[cnt.argmax()]
    return sm[m].astype(float).mean(axis=0)


# 候选元组：(y0, cx, cy, area, x0, x1, y1, comp, mid)
#   comp：这一片的二值掩码（并碎片时直接并掩码再算中心）
#   mid ：来自哪个掩码通道（只并同一通道里的碎片，别把不相干的颜色并进来）


def _is_overlay_badge(comp, x, y, ww, hh, img):
    """微信输入法/系统输入法的悬浮状态条（例如右边那个紫底白字「中」浮标）不是游戏台面：
    紫红色、块不大、bbox 里还有成片的白色字形像素。"""
    try:
        if img is None or ww > 115 or hh > 95:
            return False
        patch = img[y:y + hh, x:x + ww]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        Hh, Ss, Vv = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
        sel = comp[y:y + hh, x:x + ww]
        if not sel.any():
            return False
        hm = float(Hh[sel].mean()); sm = float(Ss[sel].mean())
        if sm < 45 or not (128 <= hm <= 174):
            return False
        white = ((Vv >= 222) & (Ss <= 32)).mean()
        return white >= 0.035
    except Exception:
        return False


def _candidates(mask, V, ban_x, ban_y, min_area, min_w, min_h, img=None, bg=None, cur=None, mid=0, allow_below=False):
    """从一张二值图里找台面候选，排除棋子脚下那块、以及不在脚底上方的。"""
    n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    h_img, w_img = mask.shape
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < min_area or ww < min_w or hh < min_h:
            continue
        # 一块台面不可能占掉大半张画面：这种连通域是背景/粘连出来的，直接扔掉
        if ww > 0.72 * w_img or hh > 0.55 * h_img or a > 0.30 * w_img * h_img:
            continue
        comp = lab == i
        if img is not None and bg is not None:
            mc = img[comp].reshape(-1, 3).astype(float).mean(axis=0)
            ref = bg[comp.nonzero()[0]].mean(axis=0) if bg.ndim == 2 else bg
            if float(np.linalg.norm(mc - ref)) < 18:   # 颜色跟同一高度的地板一样 -> 是背景渐变里的碎块（00:24 的假目标就是这种）
                continue
        if _is_overlay_badge(comp, x, y, ww, hh, img):   # 输入法悬浮状态条之类的系统浮标，不是台面
            continue
        cx, cy = _top_center(comp)
        # 只排除“棋子正踩着的那块”：横向盖住脚底、纵向包住脚底，且顶面中心就在脚底旁边
        under = (x - 8 <= ban_x <= x + ww + 8) and (y - 8 <= ban_y <= y + hh + 30)
        near = abs(cx - ban_x) <= 0.40 * ww and abs(cy - ban_y) <= 0.15 * hh + 10
        if under and near:
            # 相邻的大方块 bbox 也会盖住棋子（比如 164 宽的方块和棋子块并排），
            # 只有当候选中心离“当前块中心 cur”够近时才当成脚下这块剔除
            if cur is None or ((cx - cur[0]) ** 2 + (cy - cur[1]) ** 2) ** 0.5 <= 30:
                continue
        # 下一块通常在棋子脚底上方；但也会有比脚下块低一截的台面（往右下/左下跳）。
        # 脚底以下的候选只留像整块台面的（面积大、够宽够高），排除脚下块侧面的暗条/条纹碎片
        if cy > ban_y + 12:
            if not allow_below:
                continue
            if cy > ban_y + 170 or a < 1500 or ww < 40 or hh < 24:
                continue
            if abs(cx - ban_x) < 0.45 * ww and cy < ban_y + 70:
                continue
        out.append((int(y), cx, cy, int(a), int(x), int(x + ww - 1), int(y + hh - 1), comp, mid))
    return out


def _merged_sat_comps(H, S, inner):
    """魔方这类由一堆小色格拼成的台面：单格只有 20~35px 宽、面积三四百，
    过不了单块门槛。这里先把彩色像素膨胀把碎块并成整块，再在原始像素上算中心。"""
    satm = ((S > 45) & inner).astype(np.uint8)
    k = np.ones((21, 21), np.uint8)
    dil = cv2.dilate(satm, k)
    n, lab, st, ce = cv2.connectedComponentsWithStats(dil, 8)
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if ww < MIN_W or hh < MIN_H or a < MIN_AREA:
            continue
        comp = (lab == i) & (satm > 0)
        if comp.sum() < MIN_AREA:
            continue
        out.append(comp)
    return out


def _cand_from_comp(comp, ban_x, ban_y, cur=None, mid=100):
    """单个连通域 -> 候选，套用和 _candidates 相同的过滤"""
    ys, xs = np.nonzero(comp)
    a = len(xs)
    if a < MIN_AREA:
        return []
    x, x1, y, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    ww, hh = x1 - x + 1, y1 - y + 1
    if ww < MIN_W or hh < MIN_H:
        return []
    h_img, w_img = comp.shape
    if ww > 0.72 * w_img or hh > 0.55 * h_img or a > 0.30 * w_img * h_img:
        return []
    # 膨胀合并出来的连通域如果宽到快占半屏，那是好几块台面被并到一起了（不是魔方那种单块），不能用
    if ww > 0.45 * w_img or hh > 0.45 * h_img:
        return []
    cx, cy = _top_center(comp)
    under = (x - 8 <= ban_x <= x + ww + 8) and (y - 8 <= ban_y <= y + hh + 30)
    near = abs(cx - ban_x) <= 0.40 * ww and abs(cy - ban_y) <= 0.15 * hh + 10
    if under and near:
        return []
    if cur is not None and x <= cur[0] <= x + ww and y <= cur[1] <= y + hh:
        return []   # 这一片把当前块也粘进去了（比如绿色方块和绿色圆桌并成一块），不是单块台面
    if cy > ban_y + 12:
        return []
    return [(int(y), cx, cy, int(a), int(x), int(x1), int(y1), comp, mid)]


def _frag_compatible(a, b, max_gap=18):
    """两片是不是“同一块台面顶面被缎带/条纹/棋子从中间切开的两半”：
    - 横向紧挨或只差一个缝（gap<=18）；
    - 两片高度差不多（0.5~2 倍），且纵向大幅重叠（重叠 >= 较高那片的 55%）。
    圆柱“顶面椭圆 + 侧面柱身”这种上下叠的、以及大小悬殊的碎片，都不算同一顶面的两半。"""
    a0, b0 = a[4], b[4]      # x0
    a1, b1 = a[5], b[5]      # x1
    gap = max(b0 - a1, a0 - b1)
    if gap > max_gap:
        return False
    ha = a[6] - a[0] + 1
    hb = b[6] - b[0] + 1
    if max(ha, hb) > 2.0 * min(ha, hb):
        return False
    yov = min(a[6], b[6]) - max(a[0], b[0]) + 1
    return yov >= 0.55 * max(ha, hb)


def _union_center(grp):
    """把一组同色碎片并在同一张掩码上，按整块菱形算中心：
    x = (最左 + 最右)/2，y = (最高点 + 最低点)/2（菱形两条对角线的交点）。
    红礼盒中间那条黄缎带会把顶面切成两半：单看半边中心会偏 15~20px（偏上），
    并回整块后左右两角、上下两腰都在，中心才落到顶面正中。
    这里不能沿用 _top_center：它的“下沿外扩截断”会被缎带缺口造成的行边界跳变误触发。"""
    if len(grp) == 1:
        return grp[0][1], grp[0][2]
    u = grp[0][7].copy()
    for m in grp[1:]:
        u |= m[7]
    if int(u.sum()) < 200:
        return grp[0][1], grp[0][2]
    ys, xs = np.nonzero(u)
    return (int(xs.min()) + int(xs.max())) / 2.0, (int(ys.min()) + int(ys.max())) / 2.0


def _dot_refine(S, V, c, x0, y0, x1, y1):
    """台面顶面正中通常画着一个小白点（椭圆小圆斑）。有就按白点中心当中心；
    白箱子（白点跟顶面同色看不出来）、木凳这种没有白点的，保持原几何中心不变。"""
    cx, cy = c
    try:
        w_img = S.shape[1]; h_img = S.shape[0]
        rx0 = max(0, int(x0) - 4); rx1 = min(w_img, int(x1) + 5)
        ry0 = max(0, int(y0) - 4); ry1 = min(h_img, int(y1) + 5)
        m = ((S[ry0:ry1, rx0:rx1] <= 40) & (V[ry0:ry1, rx0:rx1] >= 225)).astype(np.uint8)
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
        bw = x1 - x0 + 1; bh = y1 - y0 + 1
        best = None
        for j in range(1, n):
            x, y, ww, hh, a = st[j]
            if a < 16 or a > 200:
                continue
            if ww < 6 or ww > 26 or hh < 5 or hh > 14:
                continue
            if ww / max(1.0, hh) > 2.8 or hh / max(1.0, ww) > 2.0:
                continue
            if a / float(ww * hh) < 0.45:
                continue
            dcx = rx0 + ce[j][0]; dcy = ry0 + ce[j][1]
            # 白点必须落在顶面范围内（顶面在整块轮廓的上半截），排除正面上的眼睛/贴纸
            if dcy > y0 + 0.55 * bh:
                continue
            dist = ((dcx - cx) ** 2 + (dcy - cy) ** 2) ** 0.5
            if dist > 0.45 * bw + 5:
                continue
            if best is None or dist < best[0]:
                best = (dist, dcx, dcy)
        if best is not None:
            return float(best[1]), float(best[2])
    except Exception:
        pass
    return c


def find_target(img, pawn, hsv=None, inner=None):
    """目标台面：取画面里最靠上（且离脚底>=40px）的那块台面顶面，返回 (cx, cy)"""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    inner = _inner(h, w) if inner is None else inner
    bx, by = (pawn[0], pawn[1]) if pawn else (-1, -1)

    bg = _row_bg(img)
    cur = find_current_block(img, pawn, hsv, inner) if pawn is not None else None

    dm = (V < 125) & (S < 45) & inner                  # 深色特殊台面
    if pawn is not None:
        x1, y1, x2, y2 = pawn[2]
        dm[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6] = False

    def collect(min_area, min_w, min_h, with_merged, min_top=0, allow_below=False):
        cands = []

        def cand(mask, mid):
            cands.extend(_candidates(mask, V, bx, by, min_area, min_w, min_h, img=img, bg=bg, cur=cur, mid=mid, allow_below=allow_below))

        for k, m in enumerate(_sat_masks(H, S, inner)):
            cand(m, k)
        cand((V >= 246) & (S < 12) & inner, 50)               # 白
        cand((V >= 215) & (V < 246) & (S < 12) & inner, 51)   # 近白
        cand((S < 12) & (V >= 140) & (V < 246) & inner, 52)   # 灰白
        cand(dm, 53)
        # 纸箱/牛皮纸色：S≈80~150、H≈12~33 的土黄色（和奶油色地板区分：地板 S 才 55~65）
        cand((H >= 12) & (H <= 33) & (S >= 80) & (S <= 150) & (V >= 150) & (V <= 240) & inner, 54)
        if with_merged:
            for comp in _merged_sat_comps(H, S, inner):
                cands.extend(_cand_from_comp(comp, bx, by, cur, mid=100))
        cands.sort(key=lambda t: (t[0], t[1]))
        # 贴图被条纹/缎带切成两片的台面（红礼盒中间一条黄缎带、白条纹方块等）：
        # 把横向紧挨、纵向重叠的同色碎片并回一整块掩码，再算中心
        used = [False] * len(cands)
        for i2, c in enumerate(cands):
            y0, cx, cy, a, x0, x1, y1, comp, mid = c
            if used[i2]:
                continue
            if y0 < min_top:
                continue
            if ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5 < 40:
                continue
            if cur is not None and ((cx - cur[0]) ** 2 + (cy - cur[1]) ** 2) ** 0.5 <= 16:
                continue
            # 棋子正踩着的那块台面（顶边就在脚底锚点这一行、横向盖住棋子）不是目标，
            # 也不能当成碎片并进旁边的目标块（12:48 卡死：白柱子被并进右边灰方块，中心拉到两块中间）
            if c[4] <= bx <= c[5] and abs(c[0] - by) <= 10 and c[0] <= by <= c[6]:
                continue
            grp = [c]
            used[i2] = True
            for j2, o in enumerate(cands):
                if j2 == i2 or used[j2] or o[8] != mid:
                    continue
                if o[4] <= bx <= o[5] and abs(o[0] - by) <= 10 and o[0] <= by <= o[6]:
                    used[j2] = True
                    continue
                if _frag_compatible(c, o):
                    grp.append(o)
                    used[j2] = True
            cc = _union_center(grp)
            gx0 = min(g[4] for g in grp); gx1 = max(g[5] for g in grp)
            gy0 = min(g[0] for g in grp); gy1 = max(g[6] for g in grp)
            cc = _dot_refine(S, V, cc, gx0, gy0, gx1, gy1)
            return cc
        return None

    t = collect(MIN_AREA, MIN_W, MIN_H, True)
    if t is None:
        # 兜底：白色细柱/小圆台这种小块只有 40x23、不够 900 像素；整屏没别的候选时放宽一次门槛
        t = collect(320, 26, 10, False, min_top=210)
    if t is None:
        # 最后兜底：下一块比脚下块低一截（画面右下/左下方向）。上面两档在脚底上方都找不到时才允许
        # 脚底下方的整块台面当目标，避免平时抢掉上方正常目标
        t = collect(MIN_AREA, MIN_W, MIN_H, True, allow_below=True)
    if t is None:
        t = collect(320, 26, 10, False, min_top=210, allow_below=True)
    return t


def find_current_block(img, pawn, hsv=None, inner=None):
    """棋子脚下这块台面的顶面中心（用来量落点偏差、校准系数）
    判定：顶面中心在棋子脚底附近（x 对齐、y 在脚底往上一点的范围内）。
    棋子站在台面上会把顶面挡掉中间一块（红礼盒被挡后还会分成左右两片），
    所以先找种子，再把同一通道里紧挨/重叠的碎片并起来算整块中心。"""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    inner = _inner(h, w) if inner is None else inner
    px = pawn[0]
    foot_y = pawn[1]          # analyze() 给的锚点已经是脚底踩台面的点
    bg = _row_bg(img)

    dm = (V < 125) & (S < 45) & inner
    px1, py1, px2, py2 = pawn[2]
    dm[max(0, py1 - 6):py2 + 6, max(0, px1 - 6):px2 + 6] = False

    def masks():
        out = [(m, k) for k, m in enumerate(_sat_masks(H, S, inner))]
        out.append(((V >= 246) & (S < 12) & inner, 50))
        out.append(((V >= 215) & (V < 246) & (S < 12) & inner, 51))
        out.append(((S < 12) & (V >= 140) & (V < 246) & inner, 52))
        out.append((dm, 53))
        return out

    def run_tier(min_area, min_w, min_h):
        best = None            # (score, item)
        pool = []
        for mask, mid in masks():
            mask = mask.copy()
            # 棋子自己的身体不是台面：只抹棋子框里“暗色”的像素（棋子身体 V≈90），
            # 别把框里的台面顶面一起抹掉（白圆柱/绿色方块顶面会被棋子整个挡住，全抹就没中心可量了）
            y0_, y1_ = max(0, py1 - 2), min(mask.shape[0], py2 + 3)
            x0_, x1_ = max(0, px1 - 2), min(mask.shape[1], px2 + 3)
            sub = mask[y0_:y1_, x0_:x1_]
            sub &= ~(V[y0_:y1_, x0_:x1_] < 128)
            n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            for i in range(1, n):
                x, y, ww, hh, a = st[i]
                if a < min_area or ww < min_w or hh < min_h:
                    continue
                if ww > 0.72 * w or hh > 0.55 * h:
                    continue
                if not (y - 45 <= foot_y <= y + hh + 5):   # 锚点在台面顶面上方 0~25px，原来 y-5 会把真正的当前块筛掉
                    continue
                comp = lab == i
                if bg is not None:
                    mc = img[comp].reshape(-1, 3).astype(float).mean(axis=0)
                    ref = bg[comp.nonzero()[0]].mean(axis=0) if bg.ndim == 2 else bg
                    if float(np.linalg.norm(mc - ref)) < 18:
                        continue
                cx, cy = _top_center(comp)
                item = (int(y), cx, cy, int(a), int(x), int(x + ww - 1), int(y + hh - 1), comp, mid)
                # 碎片都进池子（棋子站在台面中间时，左右两片分别在 px 两侧，半片不一定盖住脚底）；
                # 种子必须“盖住脚底”且中心对得上（同以前）
                pool.append(item)
                if not (x <= px <= x + ww):
                    continue
                # 顶面中心必须大致在棋子脚下：横向别偏出半个块，纵向不能明显高于脚底
                # （00:52 灰柱和白方块粘成一块，中心被拉到旁边白块 (254.5,432)，dy=-15.7 高于脚底，
                #  把下一块当成脚下块剔掉、于是认不出台子）
                if abs(cx - px) > min(ww * 0.35, 26) or not (-6 <= cy - foot_y <= 0.55 * hh + 12):
                    continue
                score = abs(cx - px) + abs(cy - foot_y)
                if best is None or score < best[0]:
                    best = (score, item)
        return best, pool

    best, pool = run_tier(MIN_AREA, MIN_W, MIN_H)
    if best is None:
        # 落在白色细柱/小圆台这种小块上时，正常门槛量不到中心 → 放宽一次量，才能继续校准
        best, pool = run_tier(180, 18, 8)
    if best is None:
        return None
    seed = best[1]
    grp = [seed]
    for item in pool:
        if item is seed or item[8] != seed[8]:
            continue
        # 只并“脚下这一块”被棋子挡开的碎片：横向贴住/重叠，且顶边高度对得上；
        # 旁边紧挨着的另一块台面（白柱子右边贴灰方块、圆盘右边贴灰箱）顶边差一截、或隔了缝，不能并
        if max(item[4] - seed[5], seed[4] - item[5]) > 1:
            continue
        if abs(item[0] - seed[0]) > 0.35 * max(seed[6] - seed[0] + 1, item[6] - item[0] + 1):
            continue
        if _frag_compatible(seed, item):
            grp.append(item)
    ux, uy = _union_center(grp)
    return (ux, uy)


def analyze(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    inner = _inner(*img.shape[:2])
    pawn = find_pawn(img, hsv, inner)
    if pawn:
        # 锚点改成"脚底踩在台面上的点"：bbox 底边往上 0.38 个身高（底座是椭圆，画到下面去了）
        cx, by, bbox = pawn
        pawn = (cx, by - 0.38 * (bbox[3] - bbox[1]), bbox)
    target = find_target(img, pawn, hsv, inner) if pawn else None
    return {"pawn": pawn, "target": target}


def distance(res):
    p, t = res.get("pawn"), res.get("target")
    if not p or not t:
        return None
    return ((p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2) ** 0.5


def debug_draw(img, res):
    im = img.copy()
    p, t = res.get("pawn"), res.get("target")
    if p:
        x1, y1, x2, y2 = p[2]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 2)
    if t:
        cv2.circle(im, (int(t[0]), int(t[1])), 6, (0, 255, 255), 2)
    if p and t:
        cv2.line(im, (int(p[0]), int(p[1])), (int(t[0]), int(t[1])), (255, 0, 255), 1)
        cv2.putText(im, f"{distance(res):.0f}px", (10, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return im