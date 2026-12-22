"""inpaint_from_segmentation(): segmentation result -> inpainted image."""
import cv2
import numpy as np
from common.cv_utils import _cv_threads, ell
from common.morphology import _gdilate, _mask_boxes_fast, _rr_box
from common.params import Params
from common.settings import _WORK_POOL
from inpainting.crops import inpaint_neat
from inpainting.geometry import _box_rr_bounds, _dilate_boxes_intersect, _gerode


def inpaint_from_segmentation(color, mask, dbg, p: Params, gray=None, is_gray=False, keep_gray=False):
    s = dbg.get("scale") if dbg else None
    circ = dbg.get("circle") if dbg else None
    circle = (circ[0] / s, circ[1] / s, circ[2] / s) if (circ is not None and s) else None
    px_scale = (1.0 / s) if s else max(color.shape[:2]) / float(p.work_size)

    H, W = color.shape[:2]
    m_bool = np.asarray(mask) > 0
    if m_bool.ndim == 3:
        m_bool = m_bool.any(axis=2)
    if m_bool.shape != (H, W):
        m_soft = cv2.resize(m_bool.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        m_bool = cv2.GaussianBlur(m_soft, (0, 0), max(1.0, 1.5 * px_scale)) > 0.5

    def _extract_dot_ink():
        if dbg is None or "pattern" not in dbg or dbg["pattern"] is None or not dbg["pattern"].any():
            return None, None
        pat_tight = dbg["pattern"].astype(np.uint8)
        if p.pattern_pad > 0:
            pat_tight = _gerode(pat_tight, ell(2 * p.pattern_pad + 3))
        ph_w, pw_w = pat_tight.shape
        py_w = np.flatnonzero(pat_tight.any(axis=1))
        if not py_w.size:
            return None, None
        px_w = np.flatnonzero(pat_tight.any(axis=0))
        sy0, sy1 = max(int(py_w[0]) - 2, 0), min(int(py_w[-1]) + 3, ph_w)
        sx0, sx1 = max(int(px_w[0]) - 2, 0), min(int(px_w[-1]) + 3, pw_w)
        py0, py1 = max(int(np.floor(sy0 * H / ph_w)) - 20, 0), min(int(np.ceil(sy1 * H / ph_w)) + 20, H)
        px0, px1 = max(int(np.floor(sx0 * W / pw_w)) - 20, 0), min(int(np.ceil(sx1 * W / pw_w)) + 20, W)
        ry0_w, ry1_w = max(int(np.floor(py0 * ph_w / H)), 0), min(int(np.ceil(py1 * ph_w / H)), ph_w)
        rx0_w, rx1_w = max(int(np.floor(px0 * pw_w / W)), 0), min(int(np.ceil(px1 * pw_w / W)), pw_w)
        pat_crop = pat_tight[ry0_w:ry1_w, rx0_w:rx1_w]
        if circ is not None:
            rr_w = _rr_box(ry0_w, ry1_w, rx0_w, rx1_w, circ)
            pat_crop = np.where(rr_w < np.float32(-(p.ring_margin + 4)), pat_crop, np.uint8(0))
        if not pat_crop.any():
            return None, None
        pz_sub = cv2.resize(pat_crop.astype(np.float32), (px1 - px0, py1 - py0), interpolation=cv2.INTER_LINEAR) > 0.5
        if not pz_sub.any():
            return None, None
        if gray is not None:
            orig_u8 = gray[py0:py1, px0:px1]
        elif color.ndim == 2:
            orig_u8 = color[py0:py1, px0:px1]
        else:
            orig_u8 = cv2.cvtColor(color[py0:py1, px0:px1], cv2.COLOR_BGR2GRAY)
        pz_2 = np.ascontiguousarray(pz_sub[::2, ::2], dtype=np.uint8)
        ring_2 = (cv2.dilate(pz_2, ell(15)) > 0) & (pz_2 == 0) & (~m_bool[py0:py1:2, px0:px1:2])
        if int(ring_2.sum()) > 50:
            vals_bg = orig_u8[::2, ::2][ring_2]
            if vals_bg.size > 65536:
                vals_bg = vals_bg[::vals_bg.size // 32768]
            bg_ref = float(np.median(vals_bg))
        else:
            bg_ref = float(np.percentile(orig_u8[::2, ::2][pz_2 > 0], 90))
        di_sub = pz_sub & (orig_u8 < (bg_ref - 65.0))
        if not di_sub.any():
            return None, None
        di = np.zeros((H, W), bool)
        di[py0:py1, px0:px1] = di_sub
        return di, (py0, py1, px0, px1)

    def _extract_text_ink():
        if dbg is None or "text_ink" not in dbg:
            return None, None
        raw_ink = dbg["text_ink"]
        if raw_ink is None or not raw_ink.any():
            return None, None
        th_w, tw_w = raw_ink.shape
        ty_w = np.flatnonzero(raw_ink.any(axis=1))
        tx_w = np.flatnonzero(raw_ink.any(axis=0))
        sy0, sy1 = max(int(ty_w[0]) - 2, 0), min(int(ty_w[-1]) + 3, th_w)
        sx0, sx1 = max(int(tx_w[0]) - 2, 0), min(int(tx_w[-1]) + 3, tw_w)
        ty0, ty1 = max(int(np.floor(sy0 * H / th_w)) - 8, 0), min(int(np.ceil(sy1 * H / th_w)) + 8, H)
        tx0, tx1 = max(int(np.floor(sx0 * W / tw_w)) - 8, 0), min(int(np.ceil(sx1 * W / tw_w)) + 8, W)
        ry0_w, ry1_w = max(int(np.floor(ty0 * th_w / H)), 0), min(int(np.ceil(ty1 * th_w / H)), th_w)
        rx0_w, rx1_w = max(int(np.floor(tx0 * tw_w / W)), 0), min(int(np.ceil(tx1 * tw_w / W)), tw_w)
        ti_sub = cv2.resize(raw_ink[ry0_w:ry1_w, rx0_w:rx1_w].astype(np.uint8),
                            (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_NEAREST)
        ti_sub = cv2.dilate(ti_sub, ell(9)) > 0
        ti = np.zeros((H, W), bool)
        ti[ty0:ty1, tx0:tx1] = ti_sub
        return ti, (ty0, ty1, tx0, tx1)

    if _WORK_POOL is not None:
        with _cv_threads(3):
            f_dot = _WORK_POOL.submit(_extract_dot_ink)
            f_txt = _WORK_POOL.submit(_extract_text_ink)
            def _apply_rim_bridge(fm):
                if circle is None or p.inpaint_rim_bridge <= 0:
                    return
                b = max(1, int(round(p.inpaint_rim_bridge * px_scale)))
                band_lim = float((p.ring_margin + 4) * px_scale)
                k_b = ell(2 * b + 1)
                for by0, by1, bx0, bx1 in _mask_boxes_fast(fm, pad=b + 2, merge_gap=2 * b + 4):
                    d_min, d_max = _box_rr_bounds(by0, by1, bx0, bx1, circle)
                    if d_min > band_lim or d_max < -band_lim:
                        continue
                    rr = np.abs(_rr_box(by0, by1, bx0, bx1, circle))
                    band = rr <= np.float32(band_lim)
                    if not band.any():
                        continue
                    sub = fm[by0:by1, bx0:bx1]
                    near = _gdilate(np.ascontiguousarray(sub, dtype=np.uint8), k_b) > 0
                    fm[by0:by1, bx0:bx1] = sub | (near & band)

            fill_mask = m_bool.copy()
            _apply_rim_bridge(fill_mask)
            dot_ink, dot_box = f_dot.result()
            text_ink_full, txt_box = f_txt.result()
    else:
        dot_ink, dot_box = _extract_dot_ink()
        text_ink_full, txt_box = _extract_text_ink()
        fill_mask = m_bool.copy()
        if circle is not None and p.inpaint_rim_bridge > 0:
            b = max(1, int(round(p.inpaint_rim_bridge * px_scale)))
            band_lim = float((p.ring_margin + 4) * px_scale)
            k_b = ell(2 * b + 1)
            for by0, by1, bx0, bx1 in _mask_boxes_fast(fill_mask, pad=b + 2, merge_gap=2 * b + 4):
                d_min, d_max = _box_rr_bounds(by0, by1, bx0, bx1, circle)
                if d_min > band_lim or d_max < -band_lim:
                    continue
                rr = np.abs(_rr_box(by0, by1, bx0, bx1, circle))
                band = rr <= np.float32(band_lim)
                if not band.any():
                    continue
                sub = fill_mask[by0:by1, bx0:bx1]
                near = _gdilate(np.ascontiguousarray(sub, dtype=np.uint8), k_b) > 0
                fill_mask[by0:by1, bx0:bx1] = sub | (near & band)

    if dot_ink is not None:
        bleed_r = max(9, int(round(25 * px_scale)) | 1)
        fill_mask |= _dilate_boxes_intersect(fill_mask, dot_ink, ell(bleed_r))

    if text_ink_full is not None:
        fill_mask |= _dilate_boxes_intersect(fill_mask, text_ink_full, ell(25))

    src_in = gray if (is_gray and gray is not None) else color
    clean, hole = inpaint_neat(
        src_in, fill_mask, circle=circle, px_scale=px_scale,
        grow=p.inpaint_grow, feather=p.inpaint_feather, halo=bool(p.inpaint_halo), halo_k=p.inpaint_halo_k, halo_iters=p.inpaint_halo_iters,
        clone=bool(p.inpaint_clone), clone_grow=p.inpaint_clone_grow, clone_band=p.inpaint_clone_band, clone_lp=p.inpaint_clone_lp,
        polar=bool(p.inpaint_polar), polar_in=p.inpaint_polar_in, polar_out=p.inpaint_polar_out,
        rim_track=bool(p.inpaint_rim_track), grain=p.inpaint_grain,
        method=p.inpaint_method, radius=p.inpaint_radius, blend_dist=p.inpaint_blend_dist,
        rim_band=p.inpaint_rim_band, rim_zone=p.inpaint_rim_zone, flatten=bool(p.inpaint_flatten),
        noise=bool(p.inpaint_noise), noise_gain=p.inpaint_noise_gain, margin=p.inpaint_margin,
        return_hole=True, protect=dot_ink
    )

    if text_ink_full is not None and txt_box is not None:
        ty0, ty1, tx0, tx1 = txt_box
        tsl = (slice(ty0, ty1), slice(tx0, tx1))
        restore = text_ink_full[tsl] & hole[tsl]
        if restore.any():
            clean[tsl][restore] = src_in[tsl][restore]
            hole[tsl][restore] = False

    if dot_ink is not None and dot_box is not None:
        py0, py1, px0, px1 = dot_box
        psl = (slice(py0, py1), slice(px0, px1))
        hit_sub = dot_ink[psl] & hole[psl]
        if hit_sub.any():
            dy, dx = np.nonzero(hit_sub)
            by0, by1 = max(py0 + int(dy.min()) - 6, 0), min(py0 + int(dy.max()) + 7, H)
            bx0, bx1 = max(px0 + int(dx.min()) - 6, 0), min(px0 + int(dx.max()) + 7, W)
            di_sub = dot_ink[by0:by1, bx0:bx1]
            a_dot = cv2.GaussianBlur(di_sub.astype(np.float32), (0, 0), 1.0)
            a_dot = np.maximum(np.clip(a_dot, 0.0, 1.0), di_sub.astype(np.float32))
            if clean.ndim == 3:
                a_dot = a_dot[..., None]
            clean[by0:by1, bx0:bx1] = np.clip(
                np.rint(clean[by0:by1, bx0:bx1].astype(np.float32) * (1.0 - a_dot)
                        + src_in[by0:by1, bx0:bx1].astype(np.float32) * a_dot),
                0, 255
            ).astype(src_in.dtype)
            hole[psl][hit_sub] = False

    if not keep_gray and is_gray and color.ndim == 3 and clean.ndim == 2:
        clean = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
    return clean, hole
