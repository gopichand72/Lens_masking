"""Segmentation-only GPU / chord-morphology wrappers and GPU RANSAC."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.gpu_backend import _GPU_LOCK, _gpu_gblur_4d, _gpu_gkern, _morph_chord, _try_fast
from common.morphology import _gdilate
from common.params import Params
from common import gpu_backend as _gb


_GPU_PIN_CACHE = {}


def _gpu_bg_and_bh21(g, gb_p, pad, p: Params):
    """Run bg_k closing + bg_smooth + ell(21)/ell(9)/ell(11) black-hats + ell(7) close + crowd in 1 CUDA residency & 1 packed uint8 download."""
    F = _gb._TORCH_F
    K_bg = ell(p.bg_k)
    K_21 = ell(21)
    K_7 = ell(7)
    sm_rad = int(round(p.bg_smooth * 3.0)) + 2
    kx_bg = int(round(p.bg_smooth * 3.0 * 2.0 + 1.0)) | 1
    r_bg = int(p.bg_k) // 2
    need_txt = bool(p.text_cluster_n >= 2 and p.text_line_thr > 0)
    need_tear = bool(p.tear_ignore)
    with _GPU_LOCK, _gb._TORCH.inference_mode():
        d_gb = _gb._GXP.asarray(gb_p)
        # 1. bg_k closing + bg_smooth on padded gb_p
        d_inner = d_gb[pad:-pad, pad:-pad]
        gh_in, gw_in = d_inner.shape
        if int(p.bg_down) >= 2 and p.bg_k >= 51:
            # Fast 2x max-pool downscale (preserves bright background floor!) + half-scale closing + half-scale smooth -> ~8x less GPU work!
            hp_, wp_ = d_gb.shape
            h2, w2 = hp_ // 2, wp_ // 2
            d_sub2 = d_gb[:h2 * 2, :w2 * 2].view(h2, 2, w2, 2).amax(dim=(1, 3))
            k_bg2 = (int(p.bg_k) // 2 + 1) | 1
            K_bg2 = ell(k_bg2)
            r_bg2 = k_bg2 // 2
            pad2 = pad // 2
            sm2 = float(p.bg_smooth) * 0.5
            sm_rad2 = int(round(sm2 * 3.0)) + 2
            kx_bg2 = int(round(sm2 * 3.0 * 2.0 + 1.0)) | 1
            d_dil2 = _morph_chord(_gb._GXP, d_sub2, K_bg2, False, np.uint8)
            if sm_rad2 < pad2 and (kx_bg2 // 2) <= sm_rad2:
                trim2 = pad2 - sm_rad2
                if trim2 > r_bg2:
                    m2 = trim2 - r_bg2
                    d_cl2 = _morph_chord(_gb._GXP, d_dil2[m2:-m2, m2:-m2], K_bg2, True, np.uint8)[r_bg2:-r_bg2, r_bg2:-r_bg2]
                else:
                    d_cl2 = _morph_chord(_gb._GXP, d_dil2, K_bg2, True, np.uint8)[trim2:-trim2, trim2:-trim2]
                sub2 = d_cl2.float().unsqueeze(0).unsqueeze(0)
                kx2 = _gpu_gkern(kx_bg2, sm2, 1)
                ky2 = _gpu_gkern(kx_bg2, sm2, 0)
                rem2 = sm_rad2 - (kx_bg2 // 2)
                bg_t2 = F.conv2d(F.conv2d(sub2, kx2), ky2)
                if rem2 > 0:
                    bg_t2 = bg_t2[:, :, rem2:-rem2, rem2:-rem2]
            else:
                d_cl2 = _morph_chord(_gb._GXP, d_dil2, K_bg2, True, np.uint8)
                bg_t2 = _gpu_gblur_4d(d_cl2.float().unsqueeze(0).unsqueeze(0), sm2, sm2, kx_bg2, kx_bg2)[:, :, pad2:-pad2, pad2:-pad2]
            bg_2d = F.interpolate(bg_t2, size=(gh_in, gw_in), mode="bilinear", align_corners=False).squeeze(0).squeeze(0).round()
            del d_dil2, d_sub2
        else:
            d_dil = _morph_chord(_gb._GXP, d_gb, K_bg, False, np.uint8)
            if sm_rad < pad and (kx_bg // 2) <= sm_rad:
                trim = pad - sm_rad
                if trim > r_bg:
                    m_sl = trim - r_bg
                    d_cl_sub = _morph_chord(_gb._GXP, d_dil[m_sl:-m_sl, m_sl:-m_sl], K_bg, True, np.uint8)[r_bg:-r_bg, r_bg:-r_bg]
                else:
                    d_cl_sub = _morph_chord(_gb._GXP, d_dil, K_bg, True, np.uint8)[trim:-trim, trim:-trim]
                sub = d_cl_sub.float().unsqueeze(0).unsqueeze(0)
                kx = _gpu_gkern(kx_bg, p.bg_smooth, 1)
                ky = _gpu_gkern(kx_bg, p.bg_smooth, 0)
                rem = sm_rad - (kx_bg // 2)
                bg_t = F.conv2d(F.conv2d(sub, kx), ky)
                if rem > 0:
                    bg_t = bg_t[:, :, rem:-rem, rem:-rem]
                bg_2d = bg_t.squeeze(0).squeeze(0).round()
            else:
                d_cl = _morph_chord(_gb._GXP, d_dil, K_bg, True, np.uint8)
                sub = d_cl.float().unsqueeze(0).unsqueeze(0)
                bg_t = _gpu_gblur_4d(sub, p.bg_smooth, p.bg_smooth, kx_bg, kx_bg)
                bg_2d = bg_t[0, 0, pad:-pad, pad:-pad].round()
            del d_dil

        # 2. ell(21) black-hat on inner gb_u8 ALREADY in VRAM!
        d_bh = _morph_chord(_gb._GXP, _morph_chord(_gb._GXP, d_inner, K_21, False, np.uint8), K_21, True, np.uint8) - d_inner

        # 3. Fuse bg_scale, d_all (kept in VRAM!), bg > roi_thr, pat_m (close ell(7)), line, and 41x41 crowd in VRAM!
        bg_den = _gb._TORCH.clamp(bg_2d, min=float(p.norm_floor))
        bg_scale_t = 150.0 / bg_den
        scale_d_t = bg_scale_t if p.norm_ref == 150.0 else (float(p.norm_ref) / bg_den)
        d_all_t = _gb._TORCH.clamp(bg_2d - d_inner.float(), min=0.0) * scale_d_t
        bh_f = d_bh.float() * bg_scale_t
        bg_gt_roi = (bg_2d > float(p.roi_thr)).to(_gb._TORCH.uint8)
        bh_gt6 = (bh_f > 6.0).to(_gb._TORCH.uint8)
        pat_m = _morph_chord(_gb._GXP, _morph_chord(_gb._GXP, bh_gt6, K_7, False, np.uint8), K_7, True, np.uint8)
        line_b = bh_f > 11.0
        line_f = line_b.float().unsqueeze(0).unsqueeze(0)
        # Exact separable 41x41 boxFilter: (1,41) + (41,1) = 82 taps instead of 1,681 taps (20.5x less GPU work!)
        c_h = F.avg_pool2d(F.pad(line_f, (20, 20, 0, 0), mode="reflect"), (1, 41), stride=1)
        crowd_2d = F.avg_pool2d(F.pad(c_h, (0, 0, 20, 20), mode="reflect"), (41, 1), stride=1).squeeze(0).squeeze(0)
        rim_cand = (line_b & (crowd_2d < 0.55)).to(_gb._TORCH.uint8)
        line_u = line_b.to(_gb._TORCH.uint8)
        pack_list = [bg_gt_roi, pat_m, line_u, rim_cand]

        # 4. Exact float32 sigma=1.0 blur (ks=9, BORDER_REFLECT_101) + ell(9) text & ell(11) tear black-hats in VRAM!
        if need_txt or need_tear:
            g_t = _gb._GXP.asarray(g).float().unsqueeze(0).unsqueeze(0)
            kx1 = _gpu_gkern(9, 1.0, 1)
            ky1 = _gpu_gkern(9, 1.0, 0)
            g1_t = F.conv2d(F.pad(g_t, (4, 4, 0, 0), mode="reflect"), kx1)
            g1_t = F.conv2d(F.pad(g1_t, (0, 0, 4, 4), mode="reflect"), ky1)
            g1_2d = _gb._TORCH.clamp(g1_t.squeeze(0).squeeze(0), 0.0, 255.0).to(_gb._TORCH.uint8)
            if need_txt:
                K_9 = ell(9)
                bh9 = (_morph_chord(_gb._GXP, _morph_chord(_gb._GXP, g1_2d, K_9, False, np.uint8), K_9, True, np.uint8) - g1_2d).float() * bg_scale_t
                pack_list.append((bh9 > float(p.text_line_thr)).to(_gb._TORCH.uint8))
                pack_list.append((bh9 > float(p.text_line_thr * 0.5)).to(_gb._TORCH.uint8))
            if need_tear:
                K_11 = ell(11)
                bh11 = (_morph_chord(_gb._GXP, _morph_chord(_gb._GXP, g1_2d, K_11, False, np.uint8), K_11, True, np.uint8) - g1_2d).float() * bg_scale_t
                pack_list.append((bh11 > float(p.tear_thr)).to(_gb._TORCH.uint8))

        # Single batched pinned-memory DMA transfer (1 sync, direct PCIe DMA!)
        packed_t = _gb._TORCH.stack(pack_list, dim=0)
        pkey = ("bg_pack", tuple(packed_t.shape))
        pin_buf = _GPU_PIN_CACHE.get(pkey)
        if pin_buf is None:
            pin_buf = _gb._TORCH.empty(packed_t.shape, dtype=_gb._TORCH.uint8, pin_memory=True)
            _GPU_PIN_CACHE[pkey] = pin_buf
        pin_buf.copy_(packed_t)
        packed = pin_buf.numpy()

    idx = 0
    bg_gt_roi_u8 = packed[idx]; idx += 1
    pat_m_u8 = packed[idx]; idx += 1
    line_u8 = packed[idx]; idx += 1
    rim_cand_u8 = packed[idx]; idx += 1
    txt_ln_u8 = txt_ln_half_u8 = tear_ln_u8 = None
    if need_txt:
        txt_ln_u8 = packed[idx]; idx += 1
        txt_ln_half_u8 = packed[idx]; idx += 1
    if need_tear:
        tear_ln_u8 = packed[idx]; idx += 1
    return d_all_t, bg_gt_roi_u8, pat_m_u8, line_u8, rim_cand_u8, txt_ln_u8, txt_ln_half_u8, tear_ln_u8


def _gpu_dark_seed(d_all_t, valid, rim_band, smear_blur, high):
    """Compute ds = blur(d_all * valid) * valid and seed_bin = (ds > high) & ~rim_band on CUDA using VRAM d_all_t."""
    gh, gw = valid.shape
    with _GPU_LOCK, _gb._TORCH.inference_mode():
        v_t = _gb._TORCH.from_numpy(np.ascontiguousarray(valid)).to(_gb._TORCH_DEV).view(1, 1, gh, gw)
        z = _gb._TORCH.zeros(1, dtype=_gb._TORCH.float32, device=_gb._TORCH_DEV)
        d_t = _gb._TORCH.where(v_t, d_all_t.view(1, 1, gh, gw), z)
        ds_t = _gpu_gblur_4d(d_t, smear_blur, smear_blur)
        ds_t = _gb._TORCH.where(v_t, ds_t, z)
        rb_t = _gb._TORCH.from_numpy(np.ascontiguousarray(rim_band)).to(_gb._TORCH_DEV).view(1, 1, gh, gw)
        seed_t = (ds_t > float(high)) & (~rb_t)
        ds_out = ds_t.view(gh, gw).cpu().numpy()
        seed_out = seed_t.view(gh, gw).to(_gb._TORCH.uint8).cpu().numpy()
    return ds_out, seed_out


def _gmorph(src, op, kernel):
    if op in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN, cv2.MORPH_BLACKHAT):
        r = _try_fast(src, kernel, 'ed' if op == cv2.MORPH_OPEN else 'de')
        if r is not None:
            return r - src if op == cv2.MORPH_BLACKHAT else r
    return cv2.morphologyEx(src, op, kernel)


def _gdilate_bbox(src, kernel, mask_nz=None):
    H, W = src.shape
    nz = (src != 0) if mask_nz is None else mask_nz
    ys = np.flatnonzero(nz.any(axis=1))
    if ys.size == 0:
        return np.zeros((H, W), src.dtype)
    xs = np.flatnonzero(nz.any(axis=0))
    ry, rx = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
    y0, y1 = max(int(ys[0]) - ry, 0), min(int(ys[-1]) + ry + 1, H)
    x0, x1 = max(int(xs[0]) - rx, 0), min(int(xs[-1]) + rx + 1, W)
    if (y1 - y0) * (x1 - x0) > 0.75 * H * W:
        return _gdilate(src, kernel)
    out = np.zeros((H, W), src.dtype)
    out[y0:y1, x0:x1] = _gdilate(np.ascontiguousarray(src[y0:y1, x0:x1]), kernel)
    return out


def _gmorph_bbox(src_u8, op, kernel, roi_mask=None):
    H, W = src_u8.shape
    ref = (src_u8 != 0) if roi_mask is None else roi_mask
    ys = np.flatnonzero(ref.any(axis=1))
    if ys.size == 0:
        return np.zeros((H, W), np.uint8)
    xs = np.flatnonzero(ref.any(axis=0))
    py = kernel.shape[0] + 2
    px = kernel.shape[1] + 2
    y0, y1 = max(int(ys[0]) - py, 0), min(int(ys[-1]) + py + 1, H)
    x0, x1 = max(int(xs[0]) - px, 0), min(int(xs[-1]) + px + 1, W)
    if (y1 - y0) * (x1 - x0) > 0.75 * H * W:
        return _gmorph(src_u8, op, kernel)
    out = np.zeros((H, W), np.uint8)
    out[y0:y1, x0:x1] = _gmorph(np.ascontiguousarray(src_u8[y0:y1, x0:x1]), op, kernel)
    return out


def _ransac_best(pts, rmin, rmax, tol, iters, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, np.float64)
    N = len(pts)
    idx = rng.integers(0, N, size=(iters, 3))
    mu = pts.mean(0)
    P = pts - mu
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    A11, A12 = 2 * (b[:, 0] - a[:, 0]), 2 * (b[:, 1] - a[:, 1])
    A21, A22 = 2 * (c[:, 0] - a[:, 0]), 2 * (c[:, 1] - a[:, 1])
    r1 = (b ** 2).sum(1) - (a ** 2).sum(1)
    r2 = (c ** 2).sum(1) - (a ** 2).sum(1)
    det = A11 * A22 - A12 * A21
    ok = np.abs(det) >= 1e-6
    det_s = np.where(ok, det, 1.0)
    cx = (r1 * A22 - A12 * r2) / det_s
    cy = (A11 * r2 - r1 * A21) / det_s
    r = np.hypot(a[:, 0] - cx, a[:, 1] - cy)
    ok &= (r >= rmin) & (r <= rmax)
    if not ok.any():
        return None
    cx, cy, r = cx[ok], cy[ok], r[ok]
    if _gb._GPU_ON and _gb._TORCH is not None:
        with _GPU_LOCK, _gb._TORCH.inference_mode():
            px = _gb._TORCH.from_numpy(P[:, 0]).to(_gb._TORCH_DEV).float()[None]
            py = _gb._TORCH.from_numpy(P[:, 1]).to(_gb._TORCH_DEV).float()[None]
            C = _gb._TORCH.from_numpy(np.stack([cx, cy, r], 1)).to(_gb._TORCH_DEV).float()
            lo2 = _gb._TORCH.clamp(C[:, 2:3] - tol, min=0.0).square()
            hi2 = (C[:, 2:3] + tol).square()
            counts = []
            for i in range(0, len(C), 512):
                ch = C[i:i + 512]
                dx = px - ch[:, 0:1]
                dy = py - ch[:, 1:2]
                d2 = dx.mul_(dx).addcmul_(dy, dy)
                counts.append(((d2 > lo2[i:i + 512]) & (d2 < hi2[i:i + 512])).sum(1))
            counts = _gb._TORCH.cat(counts).cpu().numpy()
    else:
        counts = np.array([int((np.abs(np.hypot(P[:, 0] - x, P[:, 1] - y) - rr) < tol).sum()) for x, y, rr in zip(cx, cy, r)])
    j = int(np.argmax(counts))
    return float(cx[j] + mu[0]), float(cy[j] + mu[1]), float(r[j]), int(counts[j])
