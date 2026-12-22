"""Hole filling: GPU harmonic (smooth) fill, Telea / NS, noise estimate."""
import cv2
import numpy as np
from common.gpu_backend import _GPU_LOCK, _gpu_gblur5_4d
from common import gpu_backend as _gb


def _smooth_fill_gpu(a, valid, hole, n_relax=6, gpu_cache=None):
    """Exact CUDA multi-grid harmonic pyramid fill (cached a_t, 1 download, matches CPU to ~1e-5)."""
    F = _gb._TORCH_F
    h0, w0 = a.shape
    hy = np.flatnonzero(hole.any(axis=1))
    hx = np.flatnonzero(hole.any(axis=0))
    pad_r = 2 * n_relax + 2
    ry0, ry1 = max(int(hy[0]) - pad_r, 0), min(int(hy[-1]) + pad_r + 1, h0)
    rx0, rx1 = max(int(hx[0]) - pad_r, 0), min(int(hx[-1]) + pad_r + 1, w0)

    with _GPU_LOCK, _gb._TORCH.inference_mode():
        if gpu_cache is not None and "a_t" in gpu_cache:
            a_t = gpu_cache["a_t"]
        else:
            a_t = _gb._TORCH.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(_gb._TORCH_DEV).view(1, 1, h0, w0)
            if gpu_cache is not None:
                gpu_cache["a_t"] = a_t
        v_t = _gb._TORCH.from_numpy(np.ascontiguousarray(valid)).to(_gb._TORCH_DEV).view(1, 1, h0, w0)
        cur_w = v_t.float()
        cur_v = _gb._TORCH.where(v_t, a_t, _gb._TORCH.zeros_like(a_t))
        levels = [(cur_v, cur_w)]

        while min(cur_v.shape[2], cur_v.shape[3]) > 8:
            if min(cur_v.shape[2], cur_v.shape[3]) <= 32 and bool((cur_w > 0.05).all()):
                break
            h, w = cur_v.shape[2], cur_v.shape[3]
            nh, nw = max(2, (h + 1) // 2), max(2, (w + 1) // 2)
            cur_v = F.interpolate(cur_v, size=(nh, nw), mode="area")
            cur_w = F.interpolate(cur_w, size=(nh, nw), mode="area")
            levels.append((cur_v, cur_w))

        cv_c, cw_c = levels[-1]
        known_c = cw_c > 1e-4
        w_sum = _gb._TORCH.where(known_c, cw_c, _gb._TORCH.zeros_like(cw_c)).sum()
        v_sum = _gb._TORCH.where(known_c, cv_c, _gb._TORCH.zeros_like(cv_c)).sum()
        fill_val = _gb._TORCH.where(w_sum > 0, v_sum / _gb._TORCH.clamp(w_sum, min=1e-6),
                                cv_c.sum() / _gb._TORCH.clamp(cw_c.sum(), min=1e-6))
        u = _gb._TORCH.where(known_c, cv_c / _gb._TORCH.clamp(cw_c, min=1e-4), fill_val)
        inv_w = 1.0 - cw_c
        for _ in range(16):
            bl = _gpu_gblur5_4d(u)
            u = cv_c + inv_w * bl

        for lvl in range(len(levels) - 2, -1, -1):
            cv_l, cw_l = levels[lvl]
            h, w = cv_l.shape[2], cv_l.shape[3]
            u = F.interpolate(u, size=(h, w), mode="bilinear", align_corners=False)
            if lvl == 0:
                u = _gb._TORCH.where(v_t, a_t, u)
                u_sub = u[:, :, ry0:ry1, rx0:rx1]
                h_sub = ~v_t[:, :, ry0:ry1, rx0:rx1]
                for _ in range(n_relax):
                    bl = _gpu_gblur5_4d(u_sub)
                    u_sub = _gb._TORCH.where(h_sub, bl, u_sub)
                u[:, :, ry0:ry1, rx0:rx1] = u_sub
            else:
                inv_w = 1.0 - cw_l
                u = cv_l + inv_w * u
                for _ in range(n_relax):
                    bl = _gpu_gblur5_4d(u)
                    u = cv_l + inv_w * bl

        return u.view(h0, w0).cpu().numpy()


def _smooth_fill(a, valid, n_relax=6, gpu_cache=None):
    """Multi-grid harmonic (Laplace) pyramid fill at full 1:1 resolution (CUDA if large, else CPU)."""
    a = np.asarray(a, dtype=np.float32)
    hole = ~valid
    if not hole.any():
        return a.copy()
    if not valid.any():
        return np.zeros_like(a)
    if _gb._GPU_ON and _gb._TORCH is not None and a.size >= 220_000:
        return _smooth_fill_gpu(a, valid, hole, n_relax=n_relax, gpu_cache=gpu_cache)

    cur_w = valid.astype(np.float32)
    cur_v = np.where(valid, a, 0.0).astype(np.float32)
    levels = [(cur_v, cur_w)]

    while min(cur_v.shape) > 8 and not (cur_w > 0.05).all():
        h, w = cur_v.shape
        nh, nw = max(2, (h + 1) // 2), max(2, (w + 1) // 2)
        cur_v = cv2.resize(cur_v, (nw, nh), interpolation=cv2.INTER_AREA)
        cur_w = cv2.resize(cur_w, (nw, nh), interpolation=cv2.INTER_AREA)
        levels.append((cur_v, cur_w))

    cv_c, cw_c = levels[-1]
    known_c = cw_c > 1e-4
    fill_val = float(cv_c[known_c].sum() / cw_c[known_c].sum()) if known_c.any() else float(a[valid].mean())
    u = np.where(known_c, cv_c / np.maximum(cw_c, 1e-4), fill_val).astype(np.float32)
    if (cw_c < 0.999).any():
        inv_w = 1.0 - cw_c
        for _ in range(16):
            bl = cv2.GaussianBlur(u, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)
            u = cv_c + inv_w * bl

    for lvl in range(len(levels) - 2, -1, -1):
        cv_l, cw_l = levels[lvl]
        h, w = cv_l.shape
        u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
        if lvl == 0:
            u[valid] = a[valid]
            hy = np.flatnonzero(hole.any(axis=1))
            hx = np.flatnonzero(hole.any(axis=0))
            pad_r = 2 * n_relax + 2
            y0, y1 = max(int(hy[0]) - pad_r, 0), min(int(hy[-1]) + pad_r + 1, h)
            x0, x1 = max(int(hx[0]) - pad_r, 0), min(int(hx[-1]) + pad_r + 1, w)
            u_sub = u[y0:y1, x0:x1]
            h_sub = hole[y0:y1, x0:x1]
            for _ in range(n_relax):
                bl = cv2.GaussianBlur(u_sub, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)
                u_sub[h_sub] = bl[h_sub]
        else:
            inv_w = 1.0 - cw_l
            u = cv_l + inv_w * u
            for _ in range(n_relax):
                bl = cv2.GaussianBlur(u, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)
                u = cv_l + inv_w * bl

    return u


def _telea(a, valid, radius, ns=False):
    lo, hi = float(a[valid].min()), float(a[valid].max())
    if hi - lo < 1:
        hi = lo + 1
    u8 = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    hole = (~valid).astype(np.uint8) * 255
    r = cv2.inpaint(u8, hole, max(1, int(radius)), cv2.INPAINT_NS if ns else cv2.INPAINT_TELEA)
    return r.astype(np.float32) * ((hi - lo) / 255.0) + lo


def _fill(a, valid, method, radius, blend_dist):
    if method == "smooth":
        return _smooth_fill(a, valid)
    if method in ("telea", "ns"):
        return _telea(a, valid, radius, ns=(method == "ns"))
    sm = _smooth_fill(a, valid)
    hole_ = ~valid
    d = cv2.distanceTransform(hole_.astype(np.uint8), cv2.DIST_L2, 3)
    w = np.clip(d / max(blend_dist, 1.0), 0, 1)
    band = hole_ & (d <= 2.0 * max(float(blend_dist), 1.0) + 12.0)
    if band.sum() > 0.8 * hole_.sum() or not hole_.any():
        te = _telea(a, valid, radius)
    else:
        lo, hi = float(a[valid].min()), float(a[valid].max())
        if hi - lo < 1:
            hi = lo + 1
        u8 = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        r_ = cv2.inpaint(u8, band.astype(np.uint8) * 255, max(1, int(radius)), cv2.INPAINT_TELEA)
        te = r_.astype(np.float32) * ((hi - lo) / 255.0) + lo
    return te * (1 - w) + sm * w


def _mad_sd(x, default=2.0):
    n = x.size
    if n < 200:
        return default
    if n > 65536:
        x = x[::n // 32768]
    med = float(np.median(x))
    return max(1.4826 * float(np.median(np.abs(x - med))), 0.5)
