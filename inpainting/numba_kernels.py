"""Numba kernels used by inpainting (with NumPy fallback)."""
import numpy as np
from common.numba_support import _HAS_NUMBA

if _HAS_NUMBA:
    from numba import njit


if _HAS_NUMBA:
    @njit(cache=True)
    def _polar_feather_coords_nb(gys, gxs, cx, cy, r, rho0, Nr, Nt, off, lo_b, hi_b, inv_ramp):
        n = gys.size
        wpol_r = np.empty(n, np.float32)
        u_all = np.empty(n, np.float32)
        v_all = np.empty(n, np.float32)
        keep_w = np.zeros(n, np.bool_)
        two_pi = np.float32(2.0 * np.pi)
        u_scale = np.float32(Nt / (2.0 * np.pi))
        r_lo_k = np.float32(rho0 - 2)
        r_hi_k = np.float32(rho0 + Nr + 2)
        for i in range(n):
            dx = np.float32(gxs[i]) - cx
            dy = np.float32(gys[i]) - cy
            rv = np.sqrt(dx * dx + dy * dy) - r
            d_lo = rv - lo_b
            d_hi = hi_b - rv
            d_m = d_lo if d_lo < d_hi else d_hi
            w = d_m * inv_ramp
            if w < np.float32(0.0):
                w = np.float32(0.0)
            elif w > np.float32(1.0):
                w = np.float32(1.0)
            wpol_r[i] = w
            if rv >= r_lo_k and rv <= r_hi_k:
                keep_w[i] = True
                th = np.arctan2(dy, dx)
                if th < np.float32(0.0):
                    th += two_pi
                u = th * u_scale
                u0 = int(np.floor(u))
                fu = u - np.float32(u0)
                u0m = u0 % Nt
                u1m = u0m + 1
                if u1m == Nt:
                    u1m = 0
                off_u = off[u0m] * (np.float32(1.0) - fu) + off[u1m] * fu
                u_all[i] = u
                v_all[i] = rv - np.float32(rho0) - off_u
        return wpol_r, u_all, v_all, keep_w

    @njit(cache=True)
    def _viterbi_dp(cost, lam):
        nr, n = cost.shape
        acc = np.empty((nr, n), np.float32)
        arg = np.zeros((nr, n), np.int8)
        for r in range(nr):
            acc[r, 0] = cost[r, 0]
        big = np.float32(1e9)
        for t in range(1, n):
            for r in range(nr):
                best = big
                bi = np.int8(0)
                for k in (-2, -1, 0, 1, 2):
                    pr = r - k
                    if 0 <= pr < nr:
                        v = acc[pr, t - 1] + np.float32(lam * k * k)
                        if v < best:
                            best = v
                            bi = np.int8(k)
                acc[r, t] = best + cost[r, t]
                arg[r, t] = bi
        path = np.empty(n, np.int64)
        best_r = 0
        best_v = acc[0, n - 1]
        for r in range(1, nr):
            if acc[r, n - 1] < best_v:
                best_v = acc[r, n - 1]
                best_r = r
        path[n - 1] = best_r
        for t in range(n - 1, 0, -1):
            path[t - 1] = path[t] - arg[path[t], t]
        return path

    @njit(cache=True)
    def _rim_centroid_nb(rho_c, path, d, bp, s):
        nr, n = d.shape
        yc = np.empty(n, np.float32)
        inv2s2 = np.float32(-0.5 / ((6.0 * s) * (6.0 * s)))
        for t in range(n):
            yt = rho_c[path[t]]
            if bp[t]:
                yc[t] = yt
                continue
            wsum = np.float32(0.0)
            rsum = np.float32(0.0)
            for r in range(nr):
                dt = d[r, t]
                if dt > 0.0:
                    diff = rho_c[r] - yt
                    w = np.exp(diff * diff * inv2s2) * dt
                    wsum += w
                    rsum += w * rho_c[r]
            yc[t] = yt if wsum < 1e-3 else (rsum / wsum)
        return yc

    @njit(cache=True)
    def _sample_win_nb(F_w, idx0, nw, r0, nr_w, Nt, is_per, pu, pv, out):
        n = pu.size
        r_hi = r0 + nr_w - 1
        for i in range(n):
            v = pv[i]
            if v < r0 or v > r_hi:
                continue
            u = pu[i]
            u0_g = int(np.floor(u))
            fu = u - u0_g
            u0_m = u0_g % Nt
            if is_per:
                ul0 = u0_m
                ul1 = (u0_m + 1) % Nt
            else:
                ul0 = (u0_m - idx0) % Nt
                if ul0 >= nw - 1:
                    continue
                ul1 = ul0 + 1
            v_f = v - r0
            v0 = int(np.floor(v_f))
            if v0 < 0:
                v0 = 0
            elif v0 > nr_w - 2:
                v0 = nr_w - 2
            fv = v_f - v0
            v00 = F_w[v0, ul0]
            v01 = F_w[v0, ul1]
            v10 = F_w[v0 + 1, ul0]
            v11 = F_w[v0 + 1, ul1]
            out[i] = (v00 * (1.0 - fu) + v01 * fu) * (1.0 - fv) + (v10 * (1.0 - fu) + v11 * fu) * fv

    @njit(cache=True)
    def _sample_nearest_win_nb(H_w, idx0, nw, r0, nr_w, Nt, is_per, pu, pv, out):
        n = pu.size
        for i in range(n):
            vi = int(np.rint(pv[i]))
            if vi < r0 or vi >= r0 + nr_w:
                continue
            ui = int(np.rint(pu[i])) % Nt
            if is_per:
                ul = ui
            else:
                ul = (ui - idx0) % Nt
                if ul >= nw:
                    continue
            if H_w[vi - r0, ul]:
                out[i] = True

    @njit(cache=True)
    def _interp_rows_nb(L, valid, hole, period, fallback):
        H, W = L.shape
        out = L
        for j in range(H):
            has_h = False
            n_v = 0
            first_v = -1
            last_v = -1
            for x in range(W):
                if hole[j, x]:
                    has_h = True
                if valid[j, x]:
                    if first_v < 0:
                        first_v = x
                    last_v = x
                    n_v += 1
            if not has_h:
                continue
            if n_v < 4:
                for x in range(W):
                    if hole[j, x]:
                        out[j, x] = fallback
                continue
            if first_v > 0:
                if period > 0:
                    span = np.float32(first_v + period - last_v)
                    y0 = L[j, last_v]
                    dy = L[j, first_v] - y0
                    for x in range(first_v):
                        if hole[j, x]:
                            out[j, x] = y0 + dy * np.float32(x + period - last_v) / span
                else:
                    y0 = L[j, first_v]
                    for x in range(first_v):
                        if hole[j, x]:
                            out[j, x] = y0
            pv = first_v
            x = first_v + 1
            while x <= last_v:
                if valid[j, x]:
                    if x - pv > 1:
                        y0 = L[j, pv]
                        slope = (L[j, x] - y0) / np.float32(x - pv)
                        for t in range(pv + 1, x):
                            if hole[j, t]:
                                out[j, t] = y0 + slope * np.float32(t - pv)
                    pv = x
                x += 1
            if last_v < W - 1:
                if period > 0:
                    span = np.float32(first_v + period - last_v)
                    y0 = L[j, last_v]
                    dy = L[j, first_v] - y0
                    for x in range(last_v + 1, W):
                        if hole[j, x]:
                            out[j, x] = y0 + dy * np.float32(x - last_v) / span
                else:
                    y0 = L[j, last_v]
                    for x in range(last_v + 1, W):
                        if hole[j, x]:
                            out[j, x] = y0
        return out
else:
    def _viterbi_dp(cost, lam):
        nr, n = cost.shape
        acc = np.empty_like(cost)
        arg = np.zeros(cost.shape, np.int8)
        acc[:, 0] = cost[:, 0]
        big = np.float32(1e9)
        best = np.empty(nr, np.float32)
        bi = np.empty(nr, np.int8)
        for t in range(1, n):
            prev = acc[:, t - 1]
            best.fill(big)
            bi.fill(0)
            for k in (-2, -1, 0, 1, 2):
                pen = np.float32(lam * k * k)
                if k > 0:
                    v = prev[:-k] + pen
                    m = v < best[k:]
                    best[k:][m] = v[m]
                    bi[k:][m] = k
                elif k < 0:
                    v = prev[-k:] + pen
                    m = v < best[:k]
                    best[:k][m] = v[m]
                    bi[:k][m] = k
                else:
                    m = prev < best
                    best[m] = prev[m]
                    bi[m] = 0
            acc[:, t] = best + cost[:, t]
            arg[:, t] = bi
        path = np.empty(n, np.int64)
        path[-1] = int(np.argmin(acc[:, -1]))
        for t in range(n - 1, 0, -1):
            path[t - 1] = path[t] - arg[path[t], t]
        return path

    def _rim_centroid_nb(rho_c, path, d, bp, s):
        y = rho_c[path].astype(np.float32)
        ww = np.exp(-0.5 * ((rho_c[:, None] - y[None, :]) / (6.0 * s)) ** 2) * d
        wsum = ww.sum(0)
        yc = (ww * rho_c[:, None]).sum(0) / np.maximum(wsum, 1e-6)
        return np.where(bp | (wsum < 1e-3), y, yc).astype(np.float32)

    # no numba: these kernels are only called behind `if _HAS_NUMBA:` guards
    _polar_feather_coords_nb = None
    _sample_win_nb = None
    _sample_nearest_win_nb = None
    _interp_rows_nb = None
