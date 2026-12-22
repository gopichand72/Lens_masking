"""Crop clustering and per-crop inpainting."""
import cv2
import numpy as np
from common.cv_utils import _cv_threads
from common.morphology import _mask_in
from common.settings import INPAINT_THREADS, _WORK_POOL
from inpainting.engine import _inpaint_neat_impl


INPAINT_CROPS = True


def _crop_clusters(m, circle, kw):
    H, W = m.shape
    s = float(kw.get("px_scale", 1.0))
    Pm = lambda v: int(round(v * s))
    grow, feather = Pm(kw.get("grow", 3)), Pm(kw.get("feather", 5))
    halo_ring, halo_iters = max(2, Pm(kw.get("halo_ring", 5))), int(kw.get("halo_iters", 4))
    margin = max(20, Pm(kw.get("margin", 80)))
    polar_in, polar_out = Pm(kw.get("polar_in", 140)), Pm(kw.get("polar_out", 800))
    ramp = max(1, Pm(kw.get("polar_ramp", 30)))
    sig_r = max(0.8, kw.get("polar_sig_r", 0.4) * s)
    rw = max(6, Pm(kw.get("clone_ring", 4)))
    cg = min(Pm(kw.get("clone_grow", 5)), feather)
    G = grow + halo_ring * halo_iters + feather + Pm(kw.get("clone_grow", 5)) + 12
    padp = halo_ring * halo_iters + int(3 * sig_r) + feather + ramp + 12
    use_polar = bool(circle is not None and kw.get("polar", True))
    EXTRA = 40
    _ys, _xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    by0, by1, bx0, bx1 = int(_ys[0]), int(_ys[-1]) + 1, int(_xs[0]), int(_xs[-1]) + 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(m[by0:by1, bx0:bx1].astype(np.uint8), connectivity=8)
    st = st.copy(); st[:, 0] += bx0; st[:, 1] += by0
    boxes = []
    for i in range(1, n):
        x, y, w_, h_, _a = st[i]
        ext = max(w_, h_) + 2 * G
        E = int(max(250 * s / 2.5, 1.2 * ext)) + 20
        mw = margin + (margin // 2 | 1)
        R_rim = max(mw, E) + G + rw + cg + 8 + EXTRA
        R = R_rim
        near = True
        if use_polar:
            ccx, ccy, cr = circle
            nx_, ny_ = min(max(ccx, x), x + w_), min(max(ccy, y), y + h_)
            d_min = float(np.hypot(nx_ - ccx, ny_ - ccy))
            d_max = float(max(np.hypot(xx_ - ccx, yy_ - ccy) for xx_ in (x, x + w_) for yy_ in (y, y + h_)))
            reach = G + Pm(8)
            near = bool((d_max - cr) > -(polar_in + padp + reach) and (d_min - cr) < polar_out + padp + reach)
            if not near:
                R = mw + G + rw + cg + 8 + EXTRA
        elif circle is None:
            near = False
            R = mw + G + rw + cg + 8 + EXTRA
        boxes.append([x - R, y - R, x + w_ + R, y + h_ + R, near, [i]])
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a_, b_ = boxes[i], boxes[j]
                if a_[0] < b_[2] and b_[0] < a_[2] and a_[1] < b_[3] and b_[1] < a_[3]:
                    boxes[i] = [min(a_[0], b_[0]), min(a_[1], b_[1]), max(a_[2], b_[2]), max(a_[3], b_[3]), a_[4] or b_[4], a_[5] + b_[5]]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    def align(lo, hi, n_, need):
        lo = max(int(lo), 0) // 4 * 4
        hi = min(-(-int(hi) // 4) * 4, n_)
        if hi - lo < need:
            grow_ = need - (hi - lo)
            lo2 = max(lo - (grow_ // 2) // 4 * 4, 0)
            hi = min(lo2 + need, n_)
            lo = max(hi - need, 0) // 4 * 4
        return lo, hi
    if any(bx[4] for bx in boxes):
        return None
    out = []
    for bx in boxes:
        x0, x1 = align(bx[0], bx[2], W, 1504)
        y0, y1 = align(bx[1], bx[3], H, 1504 if (x1 - x0) < 1500 else 0)
        cm = np.zeros((y1 - y0, x1 - x0), bool)
        oy0, oy1, ox0, ox1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
        if oy1 > oy0 and ox1 > ox0:
            cm[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = _mask_in(lab[oy0 - by0:oy1 - by0, ox0 - bx0:ox1 - bx0], bx[5])
        out.append((x0, y0, x1, y1, False, cm))
    return out


def _inpaint_plane_crops(plane, mask, circle, kw):
    H, W = plane.shape[:2]
    if isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (H, W):
        m = mask
    else:
        m = np.asarray(mask) > 0
        if m.ndim == 3:
            m = m.any(axis=2)
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return plane.copy(), np.zeros((H, W), bool)
    clusters = _crop_clusters(m, circle, kw)
    if clusters is None:
        return _inpaint_neat_impl(plane, m, circle, **dict(kw, return_hole=True))
    protect = kw.get("protect")
    out = plane.copy()
    region_full = np.zeros((H, W), bool)
    jobs = [(x0, y0, x1, y1, cm) for (x0, y0, x1, y1, _near, cm) in clusters]

    def run(job):
        x0, y0, x1, y1, cm = job
        k2 = dict(kw)
        k2["return_hole"] = True
        k2["protect"] = None if protect is None else protect[y0:y1, x0:x1]
        c = None if circle is None else (circle[0] - x0, circle[1] - y0, circle[2])
        return _inpaint_neat_impl(np.ascontiguousarray(plane[y0:y1, x0:x1]), cm, c, **k2)

    if len(jobs) > 1 and _WORK_POOL is not None:
        with _cv_threads(min(INPAINT_THREADS, len(jobs))):
            results = list(_WORK_POOL.map(run, jobs))
    else:
        results = [run(j) for j in jobs]
    for (x0, y0, x1, y1, _cm), (res, reg) in zip(jobs, results):
        o = out[y0:y1, x0:x1]
        o[reg] = res[reg]
        region_full[y0:y1, x0:x1] |= reg
    return out, region_full


def inpaint_neat(img, mask, circle=None, **kw):
    arr = np.asarray(img)
    grey3 = arr.ndim == 3 and arr.shape[2] >= 2 and all(np.array_equal(arr[..., 0], arr[..., c]) for c in range(1, arr.shape[2]))
    if grey3 or arr.ndim == 2:
        plane = np.ascontiguousarray(arr[..., 0]) if grey3 else arr
        if INPAINT_CROPS:
            res = _inpaint_plane_crops(plane, mask, circle, kw)
        else:
            res = _inpaint_neat_impl(plane, mask, circle, **dict(kw, return_hole=True))
        out, reg = res
        if grey3:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if arr.shape[2] == 3 else np.repeat(out[..., None], arr.shape[2], axis=2)
        return (out, reg) if kw.get("return_hole") else out
    return _inpaint_neat_impl(img, mask, circle, **kw)
