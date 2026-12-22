"""Fill planning (polar and 2-D)."""
import cv2
import numpy as np
from inpainting.clone import _pick, _remap, _rim_xy


def _plan_polar(lum, hp, invalid, comp_ys, comp_xs, ring_ys, ring_xs, Pz, s):
    H, W = lum.shape
    Dv = lum[ring_ys, ring_xs]
    rms_ring = float(np.sqrt(np.mean(hp[ring_ys, ring_xs] ** 2))) + 1e-3
    fi = _pick(comp_ys.size, 2500)
    fy, fx = comp_ys[fi].astype(np.float32), comp_xs[fi].astype(np.float32)
    ri = _pick(ring_ys.size, 9000)
    ry, rx = ring_ys[ri].astype(np.float32), ring_xs[ri].astype(np.float32)
    Dr = Dv[ri]
    allx, ally = np.concatenate([fx, rx]), np.concatenate([fy, ry])
    cy_all, cx_all = comp_ys.astype(np.float32), comp_xs.astype(np.float32)
    ext = max(float(np.ptp(comp_xs)), float(np.ptp(comp_ys)))
    dmax = int(min(Pz.Nt // 2, 3 * ext + 900 * s))
    dmin = int(max(4, 0.5 * ext))
    step = int(max(6 * s, 3))

    def evaluate(du):
        sx, sy = _rim_xy(Pz, allx, ally, du)
        if sx.min() < 2 or sy.min() < 2 or sx.max() > W - 3 or sy.max() > H - 3:
            return None
        if invalid[np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64)].any():
            return None
        nf = fx.size
        hpf = _remap(hp, sx[:nf].reshape(-1, 1), sy[:nf].reshape(-1, 1), cv2.INTER_LINEAR)
        if np.sqrt(np.mean(hpf ** 2)) > 1.6 * rms_ring + 1.0 or np.mean(np.abs(hpf) > 5 * rms_ring + 3) > 0.02:
            return None
        Sv = _remap(lum, sx[nf:].reshape(-1, 1), sy[nf:].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        return float(np.var(Dr - Sv)) * (1.0 + abs(du) / 4000.0)

    def clean(du):
        sx, sy = _rim_xy(Pz, cx_all, cy_all, du)
        if sx.min() < 2 or sy.min() < 2 or sx.max() > W - 3 or sy.max() > H - 3:
            return False
        if invalid[np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64)].any():
            return False
        hpf = _remap(hp, sx.reshape(-1, 1), sy.reshape(-1, 1), cv2.INTER_LINEAR)
        return float(np.mean(np.abs(hpf) > 6 * rms_ring + 4)) <= 0.04

    cands = {}
    for du in list(range(-dmax, -dmin + 1, step)) + list(range(dmin, dmax + 1, step)):
        c = evaluate(du)
        if c is not None:
            cands[du] = c
    if not cands:
        return None
    for du0 in sorted(cands, key=cands.get)[:4]:
        for du in range(du0 - step, du0 + step + 1, 2):
            if du not in cands:
                c = evaluate(du)
                if c is not None:
                    cands[du] = c
    for du in sorted(cands, key=cands.get)[:12]:
        if clean(du):
            return du, rms_ring
    return None


def _plan_2d(lum, hp, invalid, comp, ring, bbox, s):
    H, W = lum.shape
    y0, y1, x0, x1 = bbox
    ext = max(y1 - y0, x1 - x0)
    E = int(max(250 * s / 2.5, 1.2 * ext)) + 20
    sy0, sy1, sx0, sx1 = max(y0 - E, 0), min(y1 + E, H), max(x0 - E, 0), min(x1 + E, W)
    A = hp[sy0:sy1, sx0:sx1].astype(np.float32)
    inv = invalid[sy0:sy1, sx0:sx1].astype(np.float32)
    ty0, ty1, tx0, tx1 = y0 - sy0, y1 - sy0, x0 - sx0, x1 - sx0
    T = A[ty0:ty1, tx0:tx1].copy()
    Mk = ring[ty0:ty1, tx0:tx1].astype(np.float32)
    if Mk.sum() < 50 or T.shape[0] >= A.shape[0] or T.shape[1] >= A.shape[1]:
        return None
    T[Mk == 0] = 0
    cost = cv2.matchTemplate(A, T, cv2.TM_SQDIFF, mask=Mk) / float(Mk.sum())
    bad = cv2.matchTemplate(inv, np.ones(T.shape, np.float32), cv2.TM_CCORR) > 0.5
    en = cv2.boxFilter(A * A, -1, (T.shape[1], T.shape[0]), normalize=True, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    en = en[:cost.shape[0], :cost.shape[1]]
    e_ring = float((A[ty0:ty1, tx0:tx1] ** 2)[Mk > 0].mean()) + 1e-3
    bad |= en > 1.8 * e_ring + 2.0
    cost = np.where(bad, np.inf, cost)
    yy, xx = np.mgrid[0:cost.shape[0], 0:cost.shape[1]]
    cost = cost * (1.0 + np.hypot(yy - ty0, xx - tx0) / 800.0)
    fin = np.isfinite(cost)
    if not fin.any():
        return None
    flat = np.where(fin, cost, np.inf).ravel()
    k = int(min(300, fin.sum()))
    order = np.argpartition(flat, k - 1)[:k]
    order = order[np.argsort(flat[order])]
    rms_ring = float(np.sqrt(e_ring))
    for o in order:
        jy, jx = np.unravel_index(int(o), cost.shape)
        win = A[jy:jy + T.shape[0], jx:jx + T.shape[1]]
        if float(np.mean(np.abs(win[comp]) > 6 * rms_ring + 4)) <= 0.04:
            return (int(jy - ty0), int(jx - tx0)), rms_ring
    return None
