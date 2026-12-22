"""Polar-domain fill, robust radial model, radial crop."""
import cv2
import numpy as np
from common.cv_utils import _cv_threads
from common.gpu_backend import _GPU_LOCK, _gpu_gblur_4d
from common.morphology import _as_u8, _dilate_boxes, _mask_in
from common.settings import INPAINT_THREADS, _WORK_POOL
from inpainting.fill import _mad_sd
from inpainting.geometry import _dilate_rect_bbox, _ell_odd
from inpainting.rim import _interp_rows
from common import gpu_backend as _gb


def _blur_norm(S, valid, sig_t, sig_r, periodic):
    w = valid.astype(np.float32)
    a = S * w
    if periodic:
        pad = int(3 * sig_t) + 2
        a = np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)
        w = np.concatenate([w[:, -pad:], w, w[:, :pad]], axis=1)
    num = cv2.GaussianBlur(a, (0, 0), sigmaX=sig_t, sigmaY=sig_r, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=sig_t, sigmaY=sig_r, borderType=cv2.BORDER_REPLICATE)
    if periodic:
        num, den = num[:, pad:-pad], den[:, pad:-pad]
    return num / np.maximum(den, 1e-4)


def _gpu_blur_norm_pair(S_t, wf, sig_t, sig_r, periodic):
    """Batched [S*w, w] normalized Gaussian blur on CUDA with exact-bandwidth horizontal decimation (1:1 radial)."""
    F = _gb._TORCH_F
    h, w = S_t.shape[2], S_t.shape[3]
    pair = _gb._TORCH.cat([S_t * wf, wf], dim=0)  # (2, 1, h, w)
    ds_x = 4 if (sig_t >= 10.0 and w >= 256) else (2 if (sig_t >= 5.0 and w >= 128) else 1)
    if ds_x > 1:
        rem = w % ds_x
        if rem:
            p_r = ds_x - rem
            pair_p = F.pad(pair, (0, p_r, 0, 0), mode="circular" if periodic else "replicate")
        else:
            pair_p = pair
        pair_d = F.avg_pool2d(pair_p, kernel_size=(1, ds_x), stride=(1, ds_x))
        pair_d = _gpu_gblur_4d(pair_d, sig_t / float(ds_x), sig_r, periodic_x=periodic)
        pair_u = F.interpolate(pair_d, size=(h, w), mode="bilinear", align_corners=False)
    else:
        pair_u = _gpu_gblur_4d(pair, sig_t, sig_r, periodic_x=periodic)
    return pair_u[0:1] / _gb._TORCH.clamp(pair_u[1:2], min=1e-4)


def _robust_L_gpu(S, valid, sig_t, sig_r, periodic, g=None, gpu_cache=None):
    """GPU-resident _robust_L: cached S_t/g_t + batched 2-ch horizontal-decimated blur + sync-free median."""
    h, w = S.shape
    with _GPU_LOCK, _gb._TORCH.inference_mode():
        if gpu_cache is not None and "S_t" in gpu_cache:
            S_t, g_t = gpu_cache["S_t"], gpu_cache["g_t"]
        else:
            S_t = _gb._TORCH.from_numpy(np.ascontiguousarray(S, dtype=np.float32)).to(_gb._TORCH_DEV).view(1, 1, h, w)
            if g is not None:
                g_t = _gb._TORCH.from_numpy(np.ascontiguousarray(g, dtype=np.float32)).to(_gb._TORCH_DEV).view(1, 1, h, w)
            else:
                sb = _gpu_gblur_4d(S_t, 1.0, 1.0)
                g_t = _gb._TORCH.empty_like(sb)
                g_t[:, :, 0, :] = (sb[:, :, 1, :] - sb[:, :, 0, :]).abs()
                g_t[:, :, -1, :] = (sb[:, :, -1, :] - sb[:, :, -2, :]).abs()
                g_t[:, :, 1:-1, :] = (0.5 * (sb[:, :, 2:, :] - sb[:, :, :-2, :])).abs()
            if gpu_cache is not None:
                gpu_cache["S_t"] = S_t
                gpu_cache["g_t"] = g_t
        v_t = _gb._TORCH.from_numpy(np.ascontiguousarray(valid)).to(_gb._TORCH_DEV).view(1, 1, h, w)
        good_t = v_t
        for _ in range(2):
            Lrow = _gpu_blur_norm_pair(S_t, good_t.float(), sig_t, 0.3, periodic)
            res = S_t - Lrow
            rv = res.reshape(-1)[::7][v_t.reshape(-1)[::7]]
            n_rv = rv.numel()
            if n_rv < 200:
                thr = 7.0
            else:
                if n_rv > 65536:
                    rv = rv[::n_rv // 32768]
                med = _gb._TORCH.median(rv)
                sd = _gb._TORCH.clamp(1.4826 * _gb._TORCH.median((rv - med).abs()), min=0.5)
                thr = _gb._TORCH.clamp(3.5 * sd, min=3.0)
            good_t = v_t & (res.abs() <= thr + 2.5 * g_t)
        L_out = _gpu_blur_norm_pair(S_t, good_t.float(), sig_t, sig_r, periodic)
        return L_out.view(h, w).cpu().numpy()


def _robust_L(S, valid, sig_t, sig_r, periodic, g=None, gpu_cache=None):
    if _gb._GPU_ON and _gb._TORCH is not None and S.size >= 80_000 and S.shape[0] >= 3:
        kx_half = (int(round(sig_t * 4.0 * 2.0 + 1.0)) | 1) // 2
        if (not periodic) or kx_half < S.shape[1]:
            return _robust_L_gpu(S, valid, sig_t, sig_r, periodic, g=g, gpu_cache=gpu_cache)
    good = valid
    if g is None:
        g = np.abs(np.gradient(cv2.GaussianBlur(S, (0, 0), 1.0), axis=0))
    for _ in range(2):
        Lrow = _blur_norm(S, good, sig_t, 0.3, periodic)
        res = S - Lrow
        sd = _mad_sd(res[valid][::7])
        good = valid & (np.abs(res) <= max(3.5 * sd, 3.0) + 2.5 * g)
    return _blur_norm(S, good, sig_t, sig_r, periodic)


def _polar_grow(Pz, plane, hole, hy, hx, sig_t, sig_r, ring, k, iters, save_strips=False, extra_pad=0, plane_t=None, hole_t=None):
    margin = max(int(6 * sig_t) + ring * iters + 20, int(6 * sig_t) + 60)
    rowpad = ring * iters + int(3 * sig_r) + 6 + extra_pad
    extra_col = int(extra_pad) + 8 if (save_strips and extra_pad > 0) else 0
    wins = Pz.windows_from_pts(hy, hx, margin, rowpad, extra_col_pad=extra_col)
    if not wins:
        return ([], []) if save_strips else []
    # LPT order: start largest polar windows first so workers never stall on a single giant tail window!
    if len(wins) > 1:
        wins = sorted(wins, key=lambda w_: (w_[2] - w_[1]) * w_[0].size, reverse=True)

    def _one_win(w):
        idx, r0, r1, per = w
        S_, ins, H, gpu_cache = Pz.strip_pair_win(plane, hole, idx, r0, r1, plane_t=plane_t, mask_t=hole_t, return_gpu_cache=True)
        use_gpu_w = _gb._GPU_ON and _gb._TORCH is not None and S_.size >= 80_000 and S_.shape[0] >= 3
        g_cache = None if use_gpu_w else np.abs(np.gradient(cv2.GaussianBlur(S_, (0, 0), 1.0), axis=0))
        if use_gpu_w and gpu_cache is None:
            gpu_cache = {}
        k_ring = _ell_odd(2 * ring + 1)
        k3 = np.ones((3, 3), np.uint8)
        Hs_w, Ws_w = S_.shape
        for _ in range(iters):
            rg = _dilate_boxes(H, k_ring)
            valid = ~rg & ins
            if int(valid.sum()) < 2000:
                break
            L = _robust_L(S_, valid, sig_t, sig_r, per, g=g_cache, gpu_cache=gpu_cache)
            v_sub = valid[::4, ::4]
            fb_mean = float(S_[::4, ::4][v_sub].mean()) if v_sub.any() else float(S_[valid][::16].mean())
            Lf = _interp_rows(L, valid, rg, Pz.Nt if per else None, fb_mean)
            ys_r = np.flatnonzero(rg.any(axis=1))
            if ys_r.size == 0:
                break
            ry0_g, ry1_g = int(ys_r[0]), int(ys_r[-1]) + 1
            dy0_g = max(ry0_g - 21, 0)
            dy1_g = min(ry1_g + 21, Hs_w)
            res_b = S_[dy0_g:dy1_g] - Lf[dy0_g:dy1_g]
            near_b = valid[dy0_g:dy1_g] & _dilate_rect_bbox(rg[dy0_g:dy1_g], 41)
            T = max(k * _mad_sd(res_b[near_b]), 2.0)
            r_sl_g = slice(ry0_g - dy0_g, ry1_g - dy0_g)
            add_band = rg[ry0_g:ry1_g] & ~H[ry0_g:ry1_g] & ins[ry0_g:ry1_g] & (res_b[r_sl_g] < -T)
            if not add_band.any():
                break
            H_band = H[ry0_g:ry1_g]
            ah_band = add_band | H_band
            ys_a = np.flatnonzero(ah_band.any(axis=1))
            xs_a = np.flatnonzero(ah_band.any(axis=0))
            ay0_l, ay1_l = int(ys_a[0]), int(ys_a[-1]) + 1
            ax0, ax1 = int(xs_a[0]), int(xs_a[-1]) + 1
            asl_l = (slice(ay0_l, ay1_l), slice(ax0, ax1))
            _, lab_a = cv2.connectedComponents(np.ascontiguousarray(ah_band[asl_l], dtype=np.uint8), connectivity=8)
            touched = np.unique(lab_a[H_band[asl_l]]); touched = touched[touched > 0]
            add_sub = add_band[asl_l] & _mask_in(lab_a, touched)
            if not add_sub.any():
                break
            ay0 = ry0_g + ay0_l
            ay1 = ry0_g + ay1_l
            py0, py1 = max(ay0 - 1, 0), min(ay1 + 1, Hs_w)
            px0, px1 = max(ax0 - 1, 0), min(ax1 + 1, Ws_w)
            add_pad = np.zeros((py1 - py0, px1 - px0), np.uint8)
            add_pad[ay0 - py0:ay1 - py0, ax0 - px0:ax1 - px0] = add_sub
            H[py0:py1, px0:px1] |= (cv2.dilate(add_pad, k3) > 0)
        return idx, r0, r1, per, H, (S_ if save_strips else None), (ins if save_strips else None), (gpu_cache if save_strips else None)

    if len(wins) > 1 and _WORK_POOL is not None:
        with _cv_threads(min(INPAINT_THREADS, len(wins))):
            results = list(_WORK_POOL.map(_one_win, wins))
    else:
        results = [_one_win(w) for w in wins]
    grown_wins = []
    strips = []
    for idx, r0, r1, per, H, S_c, ins_c, g_c in results:
        grown_wins.append((idx, r0, r1, per, H))
        if save_strips and S_c is not None:
            strips.append((idx, r0, r1, per, S_c, ins_c, g_c))
    return (grown_wins, strips) if save_strips else grown_wins


def _polar_fill_one_win(Pz, plane, region, wi, w, sig_t, sig_r, grain, strip_cache=None, inplace_strip=False, plane_t=None, reg_t=None):
    idx, r0, r1, per = w
    win_rng = np.random.default_rng(wi + 17)
    S_ = ins = H = None
    gpu_c = None
    owned_S = False
    if strip_cache:
        n_idx = idx.size
        idx0 = int(idx[0]) if n_idx else -1
        for c_idx, c_r0, c_r1, c_per, c_S, c_ins, c_gc in strip_cache:
            if c_r0 <= r0 and c_r1 >= r1:
                dr0, dr1 = r0 - c_r0, r1 - c_r0
                if c_per == per and c_idx.size == n_idx and np.array_equal(c_idx, idx):
                    S_ = c_S[dr0:dr1]
                    owned_S = bool(inplace_strip)
                    if c_gc and "S_t" in c_gc:
                        if dr0 == 0 and dr1 == c_S.shape[0]:
                            gpu_c = c_gc
                        else:
                            gpu_c = {"S_t": c_gc["S_t"][:, :, dr0:dr1, :], "g_t": c_gc["g_t"][:, :, dr0:dr1, :]}
                    ins, H = Pz.mask_only_win(region, idx, r0, r1, mask_t=reg_t)
                    break
                elif (not per) and (not c_per) and c_idx.size > n_idx:
                    pos = np.flatnonzero(c_idx == idx0)
                    if pos.size and int(pos[0]) + n_idx <= c_idx.size:
                        dc0 = int(pos[0]); dc1 = dc0 + n_idx
                        if np.array_equal(c_idx[dc0:dc1], idx):
                            S_ = np.ascontiguousarray(c_S[dr0:dr1, dc0:dc1])
                            owned_S = True
                            if c_gc and "S_t" in c_gc:
                                gpu_c = {
                                    "S_t": c_gc["S_t"][:, :, dr0:dr1, dc0:dc1].contiguous(),
                                    "g_t": c_gc["g_t"][:, :, dr0:dr1, dc0:dc1].contiguous(),
                                }
                            ins, H = Pz.mask_only_win(region, idx, r0, r1, mask_t=reg_t)
                            break
                elif c_per and c_idx.size == Pz.Nt and c_idx[0] == 0:
                    S_ = np.ascontiguousarray(c_S[dr0:dr1][:, idx])
                    owned_S = True
                    if c_gc and "S_t" in c_gc and (not per) and (int(idx[-1]) - idx0 + 1 == n_idx):
                        dc0, dc1 = idx0, int(idx[-1]) + 1
                        gpu_c = {
                            "S_t": c_gc["S_t"][:, :, dr0:dr1, dc0:dc1].contiguous(),
                            "g_t": c_gc["g_t"][:, :, dr0:dr1, dc0:dc1].contiguous(),
                        }
                    ins, H = Pz.mask_only_win(region, idx, r0, r1, mask_t=reg_t)
                    break
    if S_ is None:
        S_, ins, H, gpu_c = Pz.strip_pair_win(plane, region, idx, r0, r1, plane_t=plane_t, mask_t=reg_t, return_gpu_cache=True)
        owned_S = True
    Ww = S_.shape[1]
    valid = ~H & ins
    L = _robust_L(S_, valid, sig_t, sig_r, per, gpu_cache=gpu_c)
    Lf = _interp_rows(L, valid, H, Pz.Nt if per else None, float(S_[valid][::16].mean()) if valid.any() else 0.0)
    _nz_h = cv2.findNonZero(_as_u8(H))
    if _nz_h is None:
        return idx, r0, r1, (S_ if owned_S else S_.copy())
    _pts_h = _nz_h.reshape(-1, 2)
    hx = _pts_h[:, 0].astype(np.intp)
    hy = _pts_h[:, 1].astype(np.intp)
    ry_min, ry_max = int(hy.min()), int(hy.max())
    dy0 = max(ry_min - 32, 0)
    dy1 = min(ry_max + 33, S_.shape[0])
    D_near = S_[dy0:dy1] - L[dy0:dy1]
    near_b = valid[dy0:dy1] & _dilate_rect_bbox(H[dy0:dy1], 61)
    sd = _mad_sd(D_near[near_b])
    ry_lo = max(ry_min - 2, 0)
    ry_hi = min(ry_max + 3, S_.shape[0])
    D_band = D_near[ry_lo - dy0:ry_hi - dy0]
    spk_b = cv2.dilate((np.abs(D_band) > 2.5 * sd).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    D_band[spk_b | ~valid[ry_lo:ry_hi]] = 0
    Df = np.zeros((ry_hi - ry_lo, Ww), np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(H[ry_lo:ry_hi], dtype=np.uint8), connectivity=8)
    cols_buf = None
    for i in range(1, n):
        x, y, w_, h_, _a = st[i]
        mine = lab[y:y + h_, x:x + w_] == i
        src_slice = None
        src_idx = None
        v_rows = valid[ry_lo + y:ry_lo + y + h_]
        d_rows = D_band[y:y + h_]
        for gap in (4, 12, 30, 60, 120, 250, 500):
            for sg in (1, -1):
                c0 = x + sg * (w_ + gap)
                c1 = c0 + w_
                if 0 <= c0 and c1 <= Ww:
                    if v_rows[:, c0:c1].all() and float(d_rows[:, c0:c1].std()) <= 1.5 * sd:
                        src_slice = (c0, c1)
                        break
                elif per:
                    sc = (np.arange(c0, c1) % Ww)
                    if v_rows[:, sc].all() and float(d_rows[:, sc].std()) <= 1.5 * sd:
                        src_idx = sc
                        break
            if src_slice is not None or src_idx is not None:
                break
        if src_slice is not None:
            Df[y:y + h_, x:x + w_][mine] = d_rows[:, src_slice[0]:src_slice[1]][mine]
        elif src_idx is not None:
            Df[y:y + h_, x:x + w_][mine] = d_rows[:, src_idx][mine]
        else:
            nz = cv2.GaussianBlur(win_rng.standard_normal((h_, w_), dtype=np.float32), (0, 0), 0.8)
            Df[y:y + h_, x:x + w_][mine] = (nz / max(float(nz.std()), 1e-6) * sd)[mine]
    rim_row = np.float32(-Pz.rho0 - r0)
    dy_rim = np.abs(hy.astype(np.float32) - rim_row)
    rim_half_w = np.float32(max(4.0, 2.5 * float(sig_r)))
    df_h = np.where(dy_rim <= rim_half_w, np.float32(0.0), Df[hy - ry_lo, hx])
    damp_h = np.clip(dy_rim * np.float32(1.0 / 3.0), np.float32(0.25), np.float32(1.0))
    F = S_ if owned_S else S_.copy()
    F[hy, hx] = Lf[hy, hx] + np.float32(grain) * df_h * damp_h
    return idx, r0, r1, F


def _radial_offset_prof(plane, circle, region, rim_zone, rim_band):
    H, W = plane.shape
    cx, cy, r = (float(v) for v in circle)
    rad_out = r + rim_band + 2.0
    y0, y1 = max(int(np.floor(cy - rad_out)), 0), min(int(np.ceil(cy + rad_out)) + 1, H)
    x0, x1 = max(int(np.floor(cx - rad_out)), 0), min(int(np.ceil(cx + rad_out)) + 1, W)
    ys = np.arange(y0, y1, 4, dtype=np.float32)
    xs = np.arange(x0, x1, 4, dtype=np.float32)
    rr_s = np.sqrt((ys[:, None] - np.float32(cy)) ** 2 + (xs[None, :] - np.float32(cx)) ** 2) - np.float32(r)
    sel = (~region[y0:y1:4, x0:x1:4]) & (rr_s >= -rim_zone) & (rr_s <= rim_band)
    idx = np.nonzero(sel)
    nb = int(rim_zone + rim_band + 1)
    if idx[0].size < 60:
        return None
    b = np.round(rr_s[idx]).astype(int) + rim_zone
    v = plane[y0:y1:4, x0:x1:4][idx].astype(np.float32)
    order = np.argsort(b, kind="stable")
    bs, vs = b[order], v[order]
    edges = np.searchsorted(bs, np.arange(nb + 1))
    prof = np.full(nb, np.nan)
    for i in range(nb):
        seg = vs[edges[i]:edges[i + 1]]
        if seg.size >= 15:
            prof[i] = np.median(seg)
    good = ~np.isnan(prof)
    if good.sum() < 5:
        return None
    xs_b = np.arange(nb)
    prof = np.interp(xs_b, xs_b[good], prof[good])
    return (prof - prof[:5].mean()).astype(np.float32)


def _apply_radial_crop(rr_sub, prof, rim_zone, rim_band):
    off = np.zeros(rr_sub.shape, np.float32)
    inside = (rr_sub >= -rim_zone) & (rr_sub <= rim_band)
    if inside.any():
        nb = prof.size
        bi = np.clip(np.round(rr_sub[inside]).astype(int) + rim_zone, 0, nb - 1)
        taper = np.clip((rr_sub[inside] + rim_zone) / 10.0, 0, 1)
        off[inside] = (prof[bi] * taper).astype(np.float32)
    return off
