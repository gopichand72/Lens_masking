"""Clone-source selection, remapping and despeckle."""
import cv2
import numpy as np
from common.morphology import _gdilate
from inpainting.geometry import _ell_odd


def _remap(img, x, y, interp):
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    if x.ndim == 2 and x.shape[0] < 30000 and x.shape[1] > 1:
        return cv2.remap(img, x, y, interp, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    shp, n = x.shape, x.size
    w = 1024
    m = -(-n // w)
    xf = np.zeros(m * w, np.float32); yf = np.zeros(m * w, np.float32)
    xf[:n], yf[:n] = x.ravel(), y.ravel()
    out = cv2.remap(img, xf.reshape(m, w), yf.reshape(m, w), interp, borderMode=cv2.BORDER_REFLECT)
    return out.ravel()[:n].reshape(shp).astype(np.float32)


def _clone(src, dst, mask):
    ys, xs = np.nonzero(mask)
    bx, by, bw, bh = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    lo = float(min(src[mask].min(), dst[~mask].min()))
    hi = float(max(src[mask].max(), dst[~mask].max()))
    if hi - lo < 1:
        hi = lo + 1
    k = 255.0 / (hi - lo)
    s8 = np.clip(np.rint((src - lo) * k), 0, 255).astype(np.uint8)
    d8 = np.clip(np.rint((dst - lo) * k), 0, 255).astype(np.uint8)
    out = cv2.seamlessClone(cv2.merge([s8, s8, s8]), cv2.merge([d8, d8, d8]), mask.astype(np.uint8) * 255,
                            (int(bx + bw // 2), int(by + bh // 2)), cv2.NORMAL_CLONE)
    res = dst.copy()
    res[mask] = (out[..., 0].astype(np.float32) / k + lo)[mask]
    return res


def _rim_xy(Pz, xs, ys, du):
    dx, dy = xs - Pz.cx, ys - Pz.cy
    rho = np.hypot(dx, dy) - Pz.r
    u = np.mod(np.arctan2(dy, dx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
    v = rho - Pz._off_at(u)
    u2 = u + du
    th2 = u2 * (2 * np.pi / Pz.Nt)
    r2 = Pz.r + v + Pz._off_at(u2)
    return Pz.cx + r2 * np.cos(th2), Pz.cy + r2 * np.sin(th2)


def _despeckle(src, thr, s):
    bl = cv2.GaussianBlur(src, (0, 0), max(2.0, 3.0 * s))
    sp = np.abs(src - bl) > thr
    if not sp.any():
        return src
    sp = _gdilate(sp.astype(np.uint8), _ell_odd(int(4 * s) | 1)) > 0
    w = (~sp).astype(np.float32)
    sg = max(2.0, 4.0 * s)
    num = cv2.GaussianBlur(src * w, (0, 0), sg)
    den = cv2.GaussianBlur(w, (0, 0), sg)
    out = src.copy()
    ok = sp & (den > 0.05)
    out[ok] = (num / np.maximum(den, 1e-4))[ok]
    return out


def _pick(n, k):
    if n <= k:
        return np.arange(n)
    return np.linspace(0, n - 1, k).astype(np.int64)
