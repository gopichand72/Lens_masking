"""Rim tracking (Viterbi) and row interpolation."""
import cv2
import numpy as np
from common.gpu_backend import _GPU_LOCK, _gpu_gblur_4d
from common.numba_support import _HAS_NUMBA
from inpainting.numba_kernels import _interp_rows_nb, _rim_centroid_nb, _viterbi_dp
from common import gpu_backend as _gb


def _interp_rows(L, valid, hole, period, fallback):
    if _HAS_NUMBA:
        return _interp_rows_nb(L, valid, hole, int(period) if period else 0, np.float32(fallback))
    out = L.copy()
    for j in np.nonzero(hole.any(1))[0]:
        v = np.nonzero(valid[j])[0]
        h = np.nonzero(hole[j])[0]
        if v.size >= 4:
            out[j, h] = np.interp(h, v, L[j, v], period=period)
        else:
            out[j, h] = fallback
    return out


def _track_rim(plane, hole, circle, wl, s, dil_r=0, hy=None, hx=None):
    H, W = plane.shape
    cx, cy, r = (float(v) for v in circle)
    Nt = int(round(2 * np.pi * r))
    rho = np.arange(-wl, wl + 1, dtype=np.float32)
    zero = np.zeros(Nt, np.float32)
    r_max = r + float(wl)
    if (cx - r_max) < 0.0 or (cy - r_max) < 0.0 or (cx + r_max) > (W - 1.0) or (cy + r_max) > (H - 1.0):
        return zero
    th = np.arange(Nt, dtype=np.float32) * (2 * np.pi / Nt)
    x0, x1 = max(int(np.floor(cx - r_max)) - 2, 0), min(int(np.ceil(cx + r_max)) + 3, W)
    y0, y1 = max(int(np.floor(cy - r_max)) - 2, 0), min(int(np.ceil(cy + r_max)) + 3, H)
    rr_row = (r + rho)[:, None].astype(np.float32)
    mx_s = (np.float32(cx - x0) + rr_row * np.cos(th)[None, :]).astype(np.float32)
    my_s = (np.float32(cy - y0) + rr_row * np.sin(th)[None, :]).astype(np.float32)
    S = cv2.remap(plane[y0:y1, x0:x1], mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)

    # Fast exact badc: project hole coords near rim + 1D circular dilation (skips 13MB alloc + 1.67M remap + 2D dilate!)
    if hy is not None and hx is not None:
        badc = np.zeros(Nt, bool)
        if hy.size:
            dy_h = hy.astype(np.float32) - np.float32(cy)
            dx_h = hx.astype(np.float32) - np.float32(cx)
            rr_h = np.hypot(dx_h, dy_h) - np.float32(r)
            in_r = np.abs(rr_h) <= np.float32(wl + 1.5)
            if in_r.any():
                u_h = np.mod(np.arctan2(dy_h[in_r], dx_h[in_r]), np.float32(2.0 * np.pi)) * np.float32(Nt / (2.0 * np.pi))
                ui_h = np.rint(u_h).astype(np.int64) % Nt
                badc[ui_h] = True
                # Include +1/-1 neighbor to match bilinear > 8 footprint
                badc[(ui_h - 1) % Nt] = True
                badc[(ui_h + 1) % Nt] = True
    else:
        bad = cv2.remap(hole[y0:y1, x0:x1].astype(np.uint8) * 255, mx_s, my_s, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8
        badc = bad.any(0)
    if dil_r > 0 and badc.any():
        badc = cv2.dilate(badc.view(np.uint8)[None, :], np.ones((1, 2 * dil_r + 1), np.uint8))[0] > 0

    pad = int(60 * s)
    shift = 0
    if badc[:pad].any() or badc[-pad:].any():
        gd = ~badc
        if gd.any():
            gg = np.concatenate([gd, gd]).astype(np.int8)
            best_len, best_mid, run = 0, 0, 0
            for i_ in range(gg.size):
                run = run + 1 if gg[i_] else 0
                if run > best_len and run <= Nt:
                    best_len, best_mid = run, i_ - run // 2
            shift = int(best_mid % Nt)
    if shift:
        S = np.roll(S, -shift, axis=1)
        badc = np.roll(badc, -shift)
    Sp = np.concatenate([S[:, -pad:], S, S[:, :pad]], axis=1)
    bp = np.concatenate([badc[-pad:], badc, badc[:pad]])

    corridor_lim = max(6.0 * s, min(0.35 * wl, 12.0 * s))
    corridor = np.abs(rho) <= corridor_lim
    rho_c = rho[corridor] if corridor.any() else rho
    pos = 0.80 * (Sp.shape[0] - 1)
    k0, k1 = int(np.floor(pos)), int(np.ceil(pos))
    good = ~bp
    if good.sum() < 0.2 * bp.size:
        return zero

    if _gb._GPU_ON and _gb._TORCH is not None and Sp.size >= 150_000:
        with _GPU_LOCK, _gb._TORCH.inference_mode():
            Sp_t = _gb._TORCH.from_numpy(np.ascontiguousarray(Sp, dtype=np.float32)).to(_gb._TORCH_DEV).view(1, 1, Sp.shape[0], Sp.shape[1])
            Ss_t = _gpu_gblur_4d(Sp_t, 2.0 * s, 1.0 * s).squeeze(0).squeeze(0)
            if k0 == k1:
                ref_t = Ss_t.kthvalue(k0 + 1, dim=0).values
            else:
                frac = float(pos - k0)
                v0 = Ss_t.kthvalue(k0 + 1, dim=0).values
                v1 = Ss_t.kthvalue(k1 + 1, dim=0).values
                ref_t = v0 * (1.0 - frac) + v1 * frac
            if corridor.any():
                c_idx = _gb._TORCH.from_numpy(np.nonzero(corridor)[0]).to(_gb._TORCH_DEV)
                Ss_c_t = Ss_t.index_select(0, c_idx)
            else:
                Ss_c_t = Ss_t
            d_t = _gb._TORCH.clamp((ref_t.unsqueeze(0) - Ss_c_t) / _gb._TORCH.clamp(ref_t.unsqueeze(0), min=20.0), 0.0, 1.0)
            d = d_t.cpu().numpy()
    else:
        Ss = cv2.GaussianBlur(Sp, (0, 0), sigmaX=2 * s, sigmaY=1.0 * s)
        if k0 == k1:
            ref = np.partition(Ss, k0, axis=0)[k0]
        else:
            part = np.partition(Ss, (k0, k1), axis=0)
            frac = np.float32(pos - k0)
            ref = part[k0] * (1.0 - frac) + part[k1] * frac
        Ss_c = Ss[corridor] if corridor.any() else Ss
        d = np.clip((ref[None, :] - Ss_c) / np.maximum(ref[None, :], 20.0), 0, 1)

    if float(np.median(d.max(0)[good])) < 0.15:
        return zero
    cost = (-d).astype(np.float32)
    cost[:, bp] = 0.0
    cost += (0.05 * np.abs(rho_c)[:, None] / max(float(wl), 1.0)).astype(np.float32)
    path = _viterbi_dp(cost, 0.75)

    yc = _rim_centroid_nb(rho_c, path, d, bp, np.float32(s))
    k = int(max(32 * s, 17)) | 1
    yc = cv2.GaussianBlur(yc[None, :], (0, 0), sigmaX=k / 2.5, sigmaY=0.01)[0]
    max_off = min(0.45 * wl, max(8.0 * s, 14.0))
    res = np.clip(yc[pad:-pad], -max_off, max_off).astype(np.float32)
    return np.roll(res, shift) if shift else res
