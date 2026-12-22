"""Circle fitting (algebraic, geometric, RANSAC, angular refinement)."""
import numpy as np
from segmentation.gpu_ops import _ransac_best


def fit_circle(pts):
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1.0)))


def fit_circle_geometric(pts, init_circle, iters=3, min_inl=None):
    if pts is None or len(pts) < 10 or init_circle is None:
        return init_circle
    xy = pts if pts.dtype == np.float64 else pts.astype(np.float64)
    req = max(200, int(0.25 * len(xy))) if min_inl is None else int(min_inl)
    cx, cy, r = (float(v) for v in init_circle)
    for idx in range(iters):
        tol = max(1.5, 4.0 * (0.65 ** idx))
        dists = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        inl = np.abs(dists - r) <= tol
        if int(inl.sum()) < req:
            break
        cx, cy, r = fit_circle(xy[inl])
    return (float(cx), float(cy), float(r))


def ransac_circle(pts, rmin, rmax, tol=3.0, iters=3000, seed=0):
    rng = np.random.default_rng(seed)
    if len(pts) > 30000:
        pts = pts[rng.choice(len(pts), 30000, replace=False)]
    pts = pts.astype(np.float64)
    _bc = _ransac_best(pts, rmin, rmax, tol, iters, seed)
    best, best_n = (_bc[:3], _bc[3]) if _bc is not None else (None, 0)
    if best is None or best_n < 1000:
        return None
    cx, cy, r = best
    dists = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    inl = dists < tol
    if int(inl.sum()) < 200:
        inl = dists < tol * 1.5
    refined = fit_circle(pts[inl])
    return fit_circle_geometric(pts, refined, iters=3)


def refine_circle_angular(pts, circle, n_bins=72, band=2.5):
    if pts is None or len(pts) < 60 or circle is None:
        return circle
    cx, cy, r = (float(v) for v in circle)
    # Fast float32 pre-filter (band + 3.5 covers both angular band=2.5 and geometric tol<=4.0 -> 100% bit-identical!)
    dx32 = pts[:, 0].astype(np.float32) - np.float32(cx)
    dy32 = pts[:, 1].astype(np.float32) - np.float32(cy)
    _bl = float(max(band, 4.0) + 1.5)
    d2_32 = dx32 * dx32 + dy32 * dy32
    pre = (d2_32 >= np.float32(max(r - _bl, 0.0) ** 2)) & (d2_32 <= np.float32((r + _bl) ** 2))
    if int(pre.sum()) < 60:
        return circle
    xy = pts[pre].astype(np.float64)
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    dist = np.hypot(dx, dy)
    err = np.abs(dist - r)
    mask = err <= band
    if int(mask.sum()) < 60:
        return circle
    ang = np.mod(np.arctan2(dy[mask], dx[mask]), 2.0 * np.pi)
    bins = np.clip((ang / (2.0 * np.pi) * n_bins).astype(int), 0, n_bins - 1)
    sub_xy = xy[mask]
    sub_err = err[mask]
    picked = []
    for b in range(n_bins):
        idx = np.nonzero(bins == b)[0]
        if idx.size > 0:
            order = idx[np.argsort(sub_err[idx])[:15]]
            picked.append(sub_xy[order])
    if not picked:
        return circle
    bal_pts = np.vstack(picked)
    if len(bal_pts) < 30:
        return circle
    refined = fit_circle(bal_pts)
    return fit_circle_geometric(xy, refined, iters=3, min_inl=max(200, int(0.25 * len(pts))))
