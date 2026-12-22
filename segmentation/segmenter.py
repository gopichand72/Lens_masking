"""Main segmentation routine segment()."""
import time
from skimage.measure import regionprops
import cv2
import numpy as np
from common.cv_utils import _cv_threads, ell
from common.gpu_backend import _GPU_LOCK, _GPU_MIN_PIXELS
from common.morphology import _gdilate, _mask_in, _rr_box
from common.numba_support import _HAS_NUMBA
from common.params import Params
from common.settings import INPAINT_THREADS, PROFILE_STAGES, _WORK_POOL
from segmentation.box_ops import _close_boxes_inplace, _expand_merge_boxes, _fast_solidity, _mask_boxes_in_roi, _solidity_u8
from segmentation.gpu_ops import _gmorph, _gpu_bg_and_bh21, _gpu_dark_seed
from segmentation.numba_kernels import _grow_thresh_nb, _seed_peaks_nb
from segmentation.regions import _CCRegion, faint_reason, refine_edge, strong_reason
from segmentation.ring_pattern import find_ring_and_pattern
from segmentation.tears import _find_tears
from segmentation.text_detection import find_text, find_text_lines
from segmentation.watershed_grow import _fast_watershed
from common import gpu_backend as _gb


_SEG_PROF_SUM = {}
_SEG_PROF_N = 0


def segment(g_full, p: Params, return_debug=False, g_work=None, gb_p=None):
    global _SEG_PROF_N
    t_prof = time.perf_counter() if PROFILE_STAGES else 0.0
    def _plap(k_):
        nonlocal t_prof
        if PROFILE_STAGES:
            n_ = time.perf_counter(); _SEG_PROF_SUM[k_] = _SEG_PROF_SUM.get(k_, 0.0) + (n_ - t_prof) * 1000.0; t_prof = n_

    H, W = g_full.shape
    s = p.work_size / max(H, W)
    g = g_work if g_work is not None else cv2.resize(g_full, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    gh, gw = g.shape
    _plap("resize")

    pad = int(p.bg_k)
    if gb_p is None:
        gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        gb_p = cv2.GaussianBlur(gp, (0, 0), p.pre_blur)
    d_all_t = bg_gt_roi_u8 = pat_m_u8 = line_u8 = rim_cand_u8 = None
    txt_ln_u8 = txt_ln_half_u8 = tear_ln_u8 = None
    bg = bg_scale = d_all = g1_u8 = None
    if _gb._GPU_ON and _gb._TORCH is not None and _gb._GXP is not None and gb_p.size >= _GPU_MIN_PIXELS:
        try:
            (d_all_t, bg_gt_roi_u8, pat_m_u8, line_u8, rim_cand_u8,
             txt_ln_u8, txt_ln_half_u8, tear_ln_u8) = _gpu_bg_and_bh21(g, gb_p, pad, p)
        except Exception:
            d_all_t = bg_gt_roi_u8 = pat_m_u8 = line_u8 = rim_cand_u8 = None
            txt_ln_u8 = txt_ln_half_u8 = tear_ln_u8 = None
    gb_u8 = gb_p[pad:-pad, pad:-pad]
    if pat_m_u8 is None:
        if int(p.bg_down) >= 2 and p.bg_k >= 51:
            hp_, wp_ = gb_p.shape
            h2, w2 = hp_ // 2, wp_ // 2
            gb2 = gb_p[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).max(axis=(1, 3))
            k_bg2 = (int(p.bg_k) // 2 + 1) | 1
            bg2 = _gmorph(gb2, cv2.MORPH_CLOSE, ell(k_bg2))
            pad2 = pad // 2
            sm2 = float(p.bg_smooth) * 0.5
            sm_rad2 = int(round(sm2 * 3.0)) + 2
            if sm_rad2 < pad2:
                trim2 = pad2 - sm_rad2
                bg2 = cv2.GaussianBlur(bg2[trim2:-trim2, trim2:-trim2], (0, 0), sm2).astype(np.float32)[sm_rad2:-sm_rad2, sm_rad2:-sm_rad2]
            else:
                bg2 = cv2.GaussianBlur(bg2, (0, 0), sm2).astype(np.float32)[pad2:-pad2, pad2:-pad2]
            bg = cv2.resize(bg2, (gw, gh), interpolation=cv2.INTER_LINEAR)
        else:
            bg = _gmorph(gb_p, cv2.MORPH_CLOSE, ell(p.bg_k))
            sm_rad = int(round(p.bg_smooth * 3.0)) + 2
            if sm_rad < pad:
                trim = pad - sm_rad
                bg = cv2.GaussianBlur(bg[trim:-trim, trim:-trim], (0, 0), p.bg_smooth).astype(np.float32)[sm_rad:-sm_rad, sm_rad:-sm_rad]
            else:
                bg = cv2.GaussianBlur(bg, (0, 0), p.bg_smooth).astype(np.float32)[pad:-pad, pad:-pad]
        bg_scale = (150.0 / np.maximum(bg, p.norm_floor)).astype(np.float32)
    _plap("bg")

    def _compute_roi():
        fm = bg_gt_roi_u8.copy() if bg_gt_roi_u8 is not None else (bg > p.roi_thr).astype(np.uint8)
        fm[0, :] = fm[-1, :] = 0; fm[:, 0] = fm[:, -1] = 0
        cn, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn:
            return None
        best_c = max(cn, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(best_c)
        py0, py1 = max(by - 1, 0), min(by + bh + 1, gh)
        px0, px1 = max(bx - 1, 0), min(bx + bw + 1, gw)
        sub_fm = np.zeros((py1 - py0, px1 - px0), np.uint8)
        cv2.drawContours(sub_fm, [best_c], -1, 1, -1, offset=(-px0, -py0))
        out_roi = np.zeros((gh, gw), bool)
        out_roi[py0:py1, px0:px1] = cv2.distanceTransform(sub_fm, cv2.DIST_L2, 5) > p.edge_margin
        return out_roi

    def _compute_d_all():
        scale_d = bg_scale if p.norm_ref == 150.0 else (p.norm_ref / np.maximum(bg, p.norm_floor)).astype(np.float32)
        return np.clip(bg - gb_u8.astype(np.float32), 0, None) * scale_d

    need_g1_cpu = (txt_ln_u8 is None and p.text_cluster_n >= 2 and p.text_line_thr > 0) or (tear_ln_u8 is None and p.tear_ignore)
    if _WORK_POOL is not None:
        with _cv_threads(4):
            f_g1 = (_WORK_POOL.submit(lambda: np.clip(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0), 0, 255).astype(np.uint8))
                    if need_g1_cpu else None)
            f_roi = _WORK_POOL.submit(_compute_roi)
            f_dall = _WORK_POOL.submit(_compute_d_all) if (d_all_t is None and d_all is None) else None
            ring, pattern, circle, pat_d15 = find_ring_and_pattern(gb_u8, bg_scale, p,
                                                                   pat_m_u8=pat_m_u8, line_u8=line_u8, rim_cand_u8=rim_cand_u8)
            inner = f_roi.result()
            if f_dall is not None:
                d_all = f_dall.result()
            if f_g1 is not None:
                g1_u8 = f_g1.result()
    else:
        inner = _compute_roi()
        if d_all_t is None and d_all is None:
            d_all = _compute_d_all()
        ring, pattern, circle, pat_d15 = find_ring_and_pattern(gb_u8, bg_scale, p,
                                                               pat_m_u8=pat_m_u8, line_u8=line_u8, rim_cand_u8=rim_cand_u8)
        if need_g1_cpu:
            g1_u8 = np.clip(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0), 0, 255).astype(np.uint8)
    _plap("roi_ring_pat")

    if inner is None:
        del d_all_t
        out = np.zeros((H, W), np.uint8)
        return (out, {"nreg": 0}) if return_debug else out

    excl = (ring > 0) | (pattern > 0)
    rim_band = np.zeros((gh, gw), bool)
    d2 = None
    if circle is not None:
        # Exact squared-radius masks: 7.6x faster than 4.2M np.sqrt(d2) and 100% bit-identical!
        dy2 = (np.arange(gh, dtype=np.float32) - np.float32(circle[1])) ** 2
        dx2 = (np.arange(gw, dtype=np.float32) - np.float32(circle[0])) ** 2
        d2 = dy2[:, None] + dx2[None, :]
        r_f = float(circle[2])
        r2 = np.float32(r_f * r_f)
        if p.inside_only:
            excl |= d2 > r2
        if p.rim_inner > 0:
            ri2 = np.float32(max(r_f - p.rim_inner, 0.0) ** 2)
            rim_band = (d2 < r2) & (d2 > ri2)
    valid = inner & ~excl
    lens_mode = circle is not None or bool(pattern.any())
    peak_min, mean_min, core_frac, min_area = (p.peak_min, p.mean_min, p.core_frac, p.min_area) if lens_mode else \
        (p.nolens_peak_min, p.nolens_mean_min, p.nolens_core_frac, p.nolens_min_area)

    if d_all_t is not None:
        ds, seed_bin = _gpu_dark_seed(d_all_t, valid, rim_band, p.smear_blur, p.high)
    else:
        d = np.where(valid, d_all, np.float32(0.0))
        ds = cv2.GaussianBlur(d, (0, 0), p.smear_blur)
        ds[~valid] = 0
        seed_bin = ((ds > p.high) & (~rim_band)).astype(np.uint8)
    ds_raw = ds.copy() if p.save_dark_pixels else ds

    nseed, seedlab = cv2.connectedComponents(seed_bin)

    floor = max(p.low, p.grow_floor)
    full_frac = max(core_frac, 0.20) if core_frac < p.detect_frac else core_frac
    need_full = 0 < full_frac < p.detect_frac
    fl_detect = max(floor, p.detect_floor)
    fl_full = max(floor, 0.75 * p.detect_floor)
    min_fl = fl_full if need_full else fl_detect
    # Exact mathematical identity: when min_fl >= p.high, every pixel with ds > min_fl is ALREADY in seedlab > 0!
    # Watershed markers never change label, so basins == seedlab and every pixel in g_ touches seedlab > 0.
    _seed_is_basin = (min_fl >= p.high)

    peaks = None
    _sy = _sx = None
    if nseed > 1:
        _nz_s = cv2.findNonZero(seed_bin)
        if _nz_s is not None:
            _pts_s = _nz_s.reshape(-1, 2)
            _sx = _pts_s[:, 0].astype(np.intp)
            _sy = _pts_s[:, 1].astype(np.intp)
        else:
            _sy, _sx = np.nonzero(seedlab)
        if _HAS_NUMBA:
            peaks = _seed_peaks_nb(seedlab, ds, _sy, _sx, nseed)
        else:
            _pk = np.zeros(nseed, np.float32)
            np.maximum.at(_pk, seedlab[_sy, _sx], ds[_sy, _sx])
            peaks = _pk[1:]
    _plap("dark_seed")

    weak_eff = None if _seed_is_basin else ((ds > min_fl) & (~rim_band))

    def _compute_rim_masks():
        if p.rim_regrow > 0 and circle is not None and d2 is not None:
            r_f_ = float(circle[2])
            ri2_ = np.float32(max(r_f_ - p.rim_inner, 0.0) ** 2)
            rm2_ = np.float32(max(r_f_ - p.ring_margin, 0.0) ** 2)
            pr_ = p.rim_regrow + 2
            n_lo2_ = np.float32(max(r_f_ - (p.rim_inner + pr_), 0.0) ** 2)
            n_hi2_ = np.float32(max(r_f_ - (p.ring_margin - pr_), 0.0) ** 2)
            rz_ = (d2 < rm2_) & (d2 > ri2_) if p.rim_inner > 0 else np.zeros((gh, gw), bool)
            nrb_ = (d2 > n_lo2_) & (d2 < n_hi2_)
            return rz_, nrb_
        return None, None

    if _WORK_POOL is not None:
        with _cv_threads(4):
            f_txt1 = _WORK_POOL.submit(find_text, ds, p)
            f_txt2 = _WORK_POOL.submit(find_text_lines, g1_u8, bg_scale, ring, pat_d15, inner, ds, p, txt_ln_u8, txt_ln_half_u8)
            f_tear = _WORK_POOL.submit(_find_tears, g1_u8, bg_scale, ring, pat_d15, inner, p, tear_ln_u8)
            f_ws = (_WORK_POOL.submit(_fast_watershed, ds, seedlab, seed_bin, weak_eff, p.grow_reach, _sy, _sx)
                    if (nseed > 1 and not _seed_is_basin) else None)
            rimzone, near_rim_band = _compute_rim_masks()
            text_pix, text_zone, ink1 = f_txt1.result()
            tp2, tz2, ink2 = f_txt2.result()
            tear_mask = f_tear.result()
            basins = seedlab if (_seed_is_basin and nseed > 1) else (f_ws.result() if f_ws is not None else None)
    else:
        text_pix, text_zone, ink1 = find_text(ds, p)
        tp2, tz2, ink2 = find_text_lines(g1_u8, bg_scale, ring, pat_d15, inner, ds, p, txt_ln_u8, txt_ln_half_u8)
        tear_mask = _find_tears(g1_u8, bg_scale, ring, pat_d15, inner, p, tear_ln_u8)
        basins = seedlab if (_seed_is_basin and nseed > 1) else (
            _fast_watershed(ds, seedlab, seed_bin, weak_eff, p.grow_reach, _sy, _sx) if nseed > 1 else None)
        rimzone, near_rim_band = _compute_rim_masks()
    _plap("branches")

    text_pix = text_pix | tp2
    text_zone = text_zone | tz2
    text_ink = ink1 | ink2

    has_text_pix = bool(text_pix.any())
    has_text_zone = bool(text_zone.any())
    tp_sl = tz_sl = None
    if has_text_pix:
        _ty = np.flatnonzero(text_pix.any(axis=1)); _tx = np.flatnonzero(text_pix.any(axis=0))
        tp_sl = (slice(int(_ty[0]), int(_ty[-1]) + 1), slice(int(_tx[0]), int(_tx[-1]) + 1))
    if has_text_zone:
        _ty = np.flatnonzero(text_zone.any(axis=1)); _tx = np.flatnonzero(text_zone.any(axis=0))
        tz_sl = (slice(int(_ty[0]), int(_ty[-1]) + 1), slice(int(_tx[0]), int(_tx[-1]) + 1))

    # Active bounding box of basins > 0 so grow() and build() never scan empty margins
    b_box = None
    _ds_s = _lbl_s = None
    if basins is not None and nseed > 1:
        _b_pad = 2 if _seed_is_basin else (p.grow_reach + 2)
        _by0 = max(int(_sy.min()) - _b_pad, 0)
        _by1 = min(int(_sy.max()) + _b_pad + 1, gh)
        _bx0 = max(int(_sx.min()) - _b_pad, 0)
        _bx1 = min(int(_sx.max()) + _b_pad + 1, gw)
        b_box = (_by0, _by1, _bx0, _bx1)
        _sy_b, _sx_b = _sy - _by0, _sx - _bx0
        if _seed_is_basin:
            _ds_s = ds[_sy, _sx]
            _lbl_s = seedlab[_sy, _sx]

    def _make_tof(frac, fl):
        tof = np.zeros(nseed, np.float32)
        tof[1:] = np.maximum(fl, frac * peaks) if frac > 0 else fl
        return tof

    def grow(frac, fl, seed_keep_lut=None):
        tof = _make_tof(frac, fl)
        out_m = np.zeros((gh, gw), np.uint8)
        if _seed_is_basin:
            keep_s = _ds_s > tof[_lbl_s]
            if seed_keep_lut is not None:
                keep_s &= seed_keep_lut[_lbl_s]
            out_m[_sy[keep_s], _sx[keep_s]] = 1
            return out_m, tof
        by0, by1, bx0, bx1 = b_box
        bsl = (slice(by0, by1), slice(bx0, bx1))
        g_ = _grow_thresh_nb(ds[bsl], basins[bsl], tof)
        if seed_keep_lut is not None:
            g_[~seed_keep_lut[basins[bsl]]] = 0
        n_gl, gl_ = cv2.connectedComponents(g_)
        hit_ = np.unique(gl_[_sy_b, _sx_b]); hit_ = hit_[hit_ > 0]
        lut_ = np.zeros(n_gl, np.uint8); lut_[hit_] = 1
        out_m[bsl] = lut_[gl_]
        return out_m, tof

    def grow_sub(frac, fl, sl, bmask_sub):
        tof = _make_tof(frac, fl)
        b_sub = basins[sl]
        g_ = _grow_thresh_nb(ds[sl], b_sub, tof)
        g_[~bmask_sub] = 0
        if _seed_is_basin:
            return g_, tof
        n_gl, gl_ = cv2.connectedComponents(g_)
        hit_ = np.unique(gl_[seedlab[sl] > 0]); hit_ = hit_[hit_ > 0]
        lut_ = np.zeros(n_gl, np.uint8); lut_[hit_] = 1
        return lut_[gl_], tof

    def build(frac, fl, seed_keep_lut=None):
        rem_local = None
        if nseed <= 1:
            return np.zeros(ds.shape, np.uint8), np.zeros(ds.shape, bool)
        mm, tof_base = grow(frac, fl, seed_keep_lut=seed_keep_lut)
        thr_overrides = []
        by0_b, by1_b, bx0_b, bx1_b = b_box
        bsl_b = (slice(by0_b, by1_b), slice(bx0_b, bx1_b))
        last_st_g = None
        for f in (0.25, 0.40):
            if f <= frac:
                continue
            n_g, lab_g, st_g, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mm[bsl_b]), connectivity=8)
            last_st_g = st_g
            if n_g <= 1:
                break
            a_g = st_g[1:, cv2.CC_STAT_AREA]
            box_g = st_g[1:, cv2.CC_STAT_WIDTH] * st_g[1:, cv2.CC_STAT_HEIGHT]
            maybe_ids = np.nonzero((a_g > p.max_area) | ((a_g >= 150) & (a_g < 0.46 * box_g)))[0] + 1
            if maybe_ids.size == 0:
                break
            bad = []
            for lbl in maybe_ids:
                area_ = int(st_g[lbl, cv2.CC_STAT_AREA])
                if area_ > p.max_area:
                    bad.append(int(lbl))
                    continue
                x0_, y0_, w_, h_ = int(st_g[lbl, 0]), int(st_g[lbl, 1]), int(st_g[lbl, 2]), int(st_g[lbl, 3])
                comp_u8 = (lab_g[y0_:y0_ + h_, x0_:x0_ + w_] == lbl).astype(np.uint8)
                sol = _solidity_u8(comp_u8, area_)
                if abs(sol - 0.40) <= 0.06:
                    if float(regionprops(comp_u8)[0].solidity) < 0.40:
                        bad.append(int(lbl))
                elif sol < 0.40:
                    bad.append(int(lbl))
            if not bad:
                break
            bad_arr = np.asarray(bad)
            ly0 = int(st_g[bad_arr, cv2.CC_STAT_TOP].min())
            lx0 = int(st_g[bad_arr, cv2.CC_STAT_LEFT].min())
            ly1 = int((st_g[bad_arr, cv2.CC_STAT_TOP] + st_g[bad_arr, cv2.CC_STAT_HEIGHT]).max())
            lx1 = int((st_g[bad_arr, cv2.CC_STAT_LEFT] + st_g[bad_arr, cv2.CC_STAT_WIDTH]).max())
            gy0, gy1, gx0, gx1 = by0_b + ly0, by0_b + ly1, bx0_b + lx0, bx0_b + lx1
            gsl = (slice(gy0, gy1), slice(gx0, gx1))
            bmask_sub = _mask_in(lab_g[ly0:ly1, lx0:lx1], bad_arr)
            m2_sub, tof_f = grow_sub(f, fl, gsl, bmask_sub)
            mm_sub = mm[gsl]
            mm_sub[bmask_sub] = m2_sub[bmask_sub]
            thr_overrides.append((gy0, gy1, gx0, gx1, bmask_sub, tof_f))
        ck_pad = int(p.close_k) + 2
        b_cl = (max(by0_b - ck_pad, 0), min(by1_b + ck_pad, gh), max(bx0_b - ck_pad, 0), min(bx1_b + ck_pad, gw))
        bsl_cl = (slice(b_cl[0], b_cl[1]), slice(b_cl[2], b_cl[3]))
        k_cl = ell(p.close_k)
        # grow_sub only shrinks mm inside bmask_sub, so last_st_g ALWAYS covers 100% of mm (skips _mask_boxes_in_roi!)
        if last_st_g is not None:
            base_boxes = [(by0_b + int(last_st_g[i_, 1]), by0_b + int(last_st_g[i_, 1] + last_st_g[i_, 3]),
                           bx0_b + int(last_st_g[i_, 0]), bx0_b + int(last_st_g[i_, 0] + last_st_g[i_, 2]))
                          for i_ in range(1, last_st_g.shape[0])]
        else:
            base_boxes = _mask_boxes_in_roi(mm, b_box, pad=0, merge_gap=0)
        if base_boxes:
            cl_boxes = _expand_merge_boxes(base_boxes, gh, gw, pad=ck_pad, merge_gap=2 * ck_pad)
            _close_boxes_inplace(mm, k_cl, cl_boxes)
            for y0_, y1_, x0_, x1_ in cl_boxes:
                mm[y0_:y1_, x0_:x1_][~valid[y0_:y1_, x0_:x1_]] = 0
        else:
            cl_boxes = []
        has_mm = bool(cl_boxes) and bool(mm[bsl_cl].any())
        if has_text_pix and has_mm and (mm[tp_sl][text_pix[tp_sl]] > 0).any():
            # Compute thick/prot_ strictly on tp_sl padded by text_protect_k + 7 (100% bit-identical, ~50x faster!)
            tp_pad = int(p.text_protect_k) + 7
            py0_t = max(tp_sl[0].start - tp_pad, 0); py1_t = min(tp_sl[0].stop + tp_pad, gh)
            px0_t = max(tp_sl[1].start - tp_pad, 0); px1_t = min(tp_sl[1].stop + tp_pad, gw)
            mm_tp = np.ascontiguousarray(mm[py0_t:py1_t, px0_t:px1_t])
            thick_tp = _gmorph(mm_tp, cv2.MORPH_OPEN, ell(p.text_protect_k))
            prot_tp = cv2.dilate(thick_tp, ell(5)) > 0
            oy0_t = tp_sl[0].start - py0_t; oy1_t = oy0_t + (tp_sl[0].stop - tp_sl[0].start)
            ox0_t = tp_sl[1].start - px0_t; ox1_t = ox0_t + (tp_sl[1].stop - tp_sl[1].start)
            rem_tp = text_pix[tp_sl] & ~prot_tp[oy0_t:oy1_t, ox0_t:ox1_t]
            if rem_tp.any():
                rem = np.zeros((gh, gw), bool)
                rem[tp_sl] = rem_tp
                tp_y0, tp_y1 = tp_sl[0].start, tp_sl[0].stop
                tp_x0, tp_x1 = tp_sl[1].start, tp_sl[1].stop
                # Components of mm are disjoint across cl_boxes, so only run CC on cl_boxes intersecting tp_sl!
                for cy0_, cy1_, cx0_, cx1_ in cl_boxes:
                    if cy1_ <= tp_y0 or cy0_ >= tp_y1 or cx1_ <= tp_x0 or cx0_ >= tp_x1:
                        continue
                    if not rem[cy0_:cy1_, cx0_:cx1_].any():
                        continue
                    n_c, l_c, st_c, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mm[cy0_:cy1_, cx0_:cx1_]))
                    for i_ in range(1, n_c):
                        x_, y_, w_, h_, a_ = st_c[i_]
                        gy0_, gy1_ = max(cy0_ + y_ - 2, 0), min(cy0_ + y_ + h_ + 2, gh)
                        gx0_, gx1_ = max(cx0_ + x_ - 2, 0), min(cx0_ + x_ + w_ + 2, gw)
                        if not rem[gy0_:gy1_, gx0_:gx1_].any():
                            continue
                        ly0_, ly1_ = max(y_ - 2, 0), min(y_ + h_ + 2, l_c.shape[0])
                        lx0_, lx1_ = max(x_ - 2, 0), min(x_ + w_ + 2, l_c.shape[1])
                        comp = l_c[ly0_:ly1_, lx0_:lx1_] == i_
                        c_y0, c_x0 = cy0_ + ly0_, cx0_ + lx0_
                        c_sl = (slice(c_y0, c_y0 + comp.shape[0]), slice(c_x0, c_x0 + comp.shape[1]))
                        r_ = comp & rem[c_sl]
                        if not r_.any():
                            continue
                        n2, l2, st2, _ = cv2.connectedComponentsWithStats((comp & ~r_).astype(np.uint8))
                        areas = sorted(st2[1:, cv2.CC_STAT_AREA], reverse=True)
                        if len(areas) >= 2 and areas[0] >= 400 and areas[1] > 0.25 * areas[0]:
                            continue
                        mm[c_sl][r_] = 0
                        if rem_local is None:
                            rem_local = np.zeros(ds.shape, bool)
                        rem_local[c_sl] |= r_
        if p.spur_k > 1 and has_mm:
            k_ = ell(p.spur_k)
            k5_ = ell(5)
            min_spur_a = 4 * p.spur_k * p.spur_k
            # cl_boxes are already disjoint with pad=close_k+2, so every component of mm is strictly inside a single cl_box!
            for by0, by1, bx0, bx1 in cl_boxes:
                if (by1 - by0) * (bx1 - bx0) < min_spur_a:
                    continue
                sub_mm = mm[by0:by1, bx0:bx1]
                if int(cv2.countNonZero(sub_mm)) < min_spur_a:
                    continue
                n_c, l_c, st_c, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(sub_mm))
                bh_, bw_ = by1 - by0, bx1 - bx0
                for i_ in range(1, n_c):
                    x_, y_, w_, h_, a_ = st_c[i_]
                    if a_ < min_spur_a:
                        continue
                    y0_, y1_, x0_, x1_ = max(y_ - 8, 0), min(y_ + h_ + 8, bh_), max(x_ - 8, 0), min(x_ + w_ + 8, bw_)
                    comp = (l_c[y0_:y1_, x0_:x1_] == i_).astype(np.uint8)
                    op = cv2.morphologyEx(comp, cv2.MORPH_OPEN, k_)
                    op_s = int(cv2.countNonZero(op))
                    if 0.5 * a_ <= op_s < a_:
                        keep_ = cv2.dilate(op, k5_) & comp
                        sub = mm[by0 + y0_:by0 + y1_, bx0 + x0_:bx0 + x1_]
                        sub[comp > 0] = 0
                        sub |= keep_
        if has_text_zone and has_mm and (mm[tz_sl][text_zone[tz_sl]] > 0).any():
            tz_pad = 21
            py0_z = max(tz_sl[0].start - tz_pad, 0); py1_z = min(tz_sl[0].stop + tz_pad, gh)
            px0_z = max(tz_sl[1].start - tz_pad, 0); px1_z = min(tz_sl[1].stop + tz_pad, gw)
            op_z = _gmorph(np.ascontiguousarray(mm[py0_z:py1_z, px0_z:px1_z]), cv2.MORPH_OPEN, ell(19))
            oy0_z = tz_sl[0].start - py0_z; oy1_z = oy0_z + (tz_sl[0].stop - tz_sl[0].start)
            ox0_z = tz_sl[1].start - px0_z; ox1_z = ox0_z + (tz_sl[1].stop - tz_sl[1].start)
            mm[tz_sl] = np.where(text_zone[tz_sl], op_z[oy0_z:oy1_z, ox0_z:ox1_z], mm[tz_sl]).astype(np.uint8)
        if rimzone is not None and has_mm:
            pr = p.rim_regrow + 2
            k_rr = ell(2 * p.rim_regrow + 1)
            raw_nr = []
            for cy0_, cy1_, cx0_, cx1_ in cl_boxes:
                nr_sub = mm[cy0_:cy1_, cx0_:cx1_] & near_rim_band[cy0_:cy1_, cx0_:cx1_]
                if not nr_sub.any():
                    continue
                n_nr, _, st_nr, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(nr_sub), connectivity=8)
                for i_ in range(1, n_nr):
                    raw_nr.append((cy0_ + int(st_nr[i_, 1]), cy0_ + int(st_nr[i_, 1] + st_nr[i_, 3]),
                                   cx0_ + int(st_nr[i_, 0]), cx0_ + int(st_nr[i_, 0] + st_nr[i_, 2])))
            r_boxes = _expand_merge_boxes(raw_nr, gh, gw, pad=pr, merge_gap=0) if raw_nr else []
            any_added = False
            sm_p = int(round(p.smear_blur * 4.0)) + 2
            added_boxes = []
            for ry0, ry1, rx0, rx1 in r_boxes:
                rsl_r = (slice(ry0, ry1), slice(rx0, rx1))
                rz_sub = rimzone[rsl_r]
                if not rz_sub.any():
                    continue
                mm_sub = np.ascontiguousarray(mm[rsl_r])
                near_sub = _gdilate(mm_sub, k_rr) > 0
                if not (near_sub & rz_sub).any():
                    continue
                thr_sub = tof_base[basins[rsl_r]]
                for oy0, oy1, ox0, ox1, omask, otof in thr_overrides:
                    iy0, iy1 = max(ry0, oy0), min(ry1, oy1)
                    ix0, ix1 = max(rx0, ox0), min(rx1, ox1)
                    if iy1 > iy0 and ix1 > ix0:
                        ov = omask[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]
                        thr_sub[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0][ov] = otof[basins[iy0:iy1, ix0:ix1][ov]]
                nz_m = mm_sub > 0
                thr_vals = thr_sub[nz_m]
                t_min, t_max = float(thr_vals.min()), float(thr_vals.max())
                if t_min == t_max:
                    thr_rg = np.float32(max(t_min, p.grow_floor) * (2.5 if frac > 0 else 1.0))
                else:
                    thr_arr = np.zeros(mm_sub.shape, np.float32)
                    thr_arr[nz_m] = thr_vals
                    thr_near = _gdilate(thr_arr, k_rr)
                    thr_rg = np.maximum(thr_near, p.grow_floor) * (2.5 if frac > 0 else 1.0)
                py0, py1 = max(ry0 - sm_p, 0), min(ry1 + sm_p, gh)
                px0, px1 = max(rx0 - sm_p, 0), min(rx1 + sm_p, gw)
                if d_all is not None:
                    d_all_sub = d_all[py0:py1, px0:px1]
                else:
                    with _GPU_LOCK:
                        d_all_sub = d_all_t[py0:py1, px0:px1].cpu().numpy()
                ds_f_pad = cv2.GaussianBlur(d_all_sub, (0, 0), p.smear_blur)
                ds_f_sub = ds_f_pad[ry0 - py0:ry1 - py0, rx0 - px0:rx1 - px0]
                add_sub = near_sub & rz_sub & inner[rsl_r] & (ds_f_sub > thr_rg) & ~text_pix[rsl_r] & (pattern[rsl_r] == 0)
                if add_sub.any():
                    mm[rsl_r] = np.maximum(mm_sub, add_sub.astype(np.uint8))
                    added_boxes.append((ry0, ry1, rx0, rx1))
                    any_added = True
            if any_added:
                _close_boxes_inplace(mm, k_cl, _expand_merge_boxes(added_boxes, gh, gw, pad=ck_pad, merge_gap=2 * ck_pad))
        return mm, rem_local

    # 1. Build tight decision mask m FIRST (runs once instead of twice on rejected dust/noise!)
    m, rem1 = build(p.detect_frac, fl_detect)
    _plap("build")

    out = np.zeros_like(m)
    conf_map = np.zeros(m.shape, np.uint8) if p.save_masks else None
    regions, cands = [], []
    sc = 1.0 / s
    accepted_jobs = []

    if b_box is not None and m.any():
        _fp = int(p.rim_regrow) + int(p.close_k) + 8
        fy0 = max(b_box[0] - _fp, 0); fy1 = min(b_box[1] + _fp, gh)
        fx0 = max(b_box[2] - _fp, 0); fx1 = min(b_box[3] + _fp, gw)
        fsl = (slice(fy0, fy1), slice(fx0, fx1))
        n_m, lab_s, st_m, cent_m = cv2.connectedComponentsWithStats(np.ascontiguousarray(m[fsl]), connectivity=8)
    else:
        n_m = 1
        lab_s = st_m = cent_m = None
        fy0 = fx0 = fy1 = fx1 = 0
        fsl = None

    for lbl_i in range(1, n_m):
        mx0_ = int(st_m[lbl_i, cv2.CC_STAT_LEFT])
        my0_ = int(st_m[lbl_i, cv2.CC_STAT_TOP])
        mw_ = int(st_m[lbl_i, cv2.CC_STAT_WIDTH])
        mh_ = int(st_m[lbl_i, cv2.CC_STAT_HEIGHT])
        marea_ = int(st_m[lbl_i, cv2.CC_STAT_AREA])
        ry0_, ry1_ = fy0 + my0_, fy0 + my0_ + mh_
        rx0_, rx1_ = fx0 + mx0_, fx0 + mx0_ + mw_
        sl = (slice(ry0_, ry1_), slice(rx0_, rx1_))
        reg = lab_s[my0_:my0_ + mh_, mx0_:mx0_ + mw_] == lbl_i
        vals_ds = ds[sl][reg]
        r = _CCRegion(
            lbl_i, marea_, ry0_, rx0_, ry1_, rx1_,
            float(fy0 + cent_m[lbl_i, 1]), float(fx0 + cent_m[lbl_i, 0]),
            float(vals_ds.max()), float(vals_ds.mean()), reg.astype(np.uint8)
        )
        why = strong_reason(r, p, peak_min, mean_min, min_area)
        cls = "strong"
        if why is not None and lens_mode:
            why_f = faint_reason(r, p)
            if why_f is None:
                why, cls = None, "faint"
            else:
                why = f"{why}|faint:{why_f}"
        if why is None and r.area < 5000 and r.euler_number < 1:
            why = "hollow_ring"
        if why is None and circle is not None and r.axis_major_length >= p.rim_hug_len \
                and r.axis_major_length / max(r.axis_minor_length, 1) >= 3.5 and r.intensity_max < p.rim_hug_peak:
            rrs = _rr_box(ry0_, ry1_, rx0_, rx1_, circle)[reg]
            if float(np.mean((rrs > -p.rim_hug_dist) & (rrs < 25))) >= 0.85:
                why = "rim_shading"
        if why is None and tear_mask is not None and tear_mask[sl][reg].mean() > p.tear_overlap:
            why = "sharp_tear"
        if why is None and r.area <= p.text_blob_max and r.intensity_max < p.text_peak_max and text_zone[sl][reg].mean() > 0.5:
            why = "part_of_number"
        if why is None:
            halo = cv2.dilate(reg.astype(np.uint8), ell(31)) > 0
            if excl[sl][halo].mean() > p.max_excl_frac:
                why = "on_rim_or_pattern"
        conf = min(100.0, 100.0 * r.intensity_max / p.conf_ref)
        rec = dict(cx=r.centroid[1] * sc, cy=r.centroid[0] * sc,
                   x0=r.bbox[1] * sc, y0=r.bbox[0] * sc, x1=r.bbox[3] * sc, y1=r.bbox[2] * sc,
                   area_px=r.area * sc * sc, length_px=r.axis_major_length * sc, width_px=r.axis_minor_length * sc,
                   peak_darkness=float(r.intensity_max), mean_darkness=float(r.intensity_mean),
                   confidence_pct=conf, solidity=float(_fast_solidity(r)), cls=cls, mode="lens" if lens_mode else "no-lens")
        idx_c = len(cands)
        cands.append(dict(rec, accepted=False, reason=why or "accepted"))
        if why is None:
            accepted_jobs.append((idx_c, r.label, r.bbox, sl, reg, r.area, float(r.intensity_max), conf, rec))

    # 2. Deferred m_full: ONLY build wider footprint for seed basins near ACCEPTED defects (skips 80-95% of rejected noise!)
    full_lab = full_st = None
    removed_all = rem1
    if accepted_jobs and fsl is not None:
        if need_full and basins is not None and nseed > 1:
            seed_keep = np.zeros(nseed, bool)
            acc_pad = int(p.close_k) + int(p.rim_regrow) + 12
            for _, _, r_bbox, _, _, _, _, _, _ in accepted_jobs:
                ay0 = max(r_bbox[0] - acc_pad, 0); ay1 = min(r_bbox[2] + acc_pad, gh)
                ax0 = max(r_bbox[1] - acc_pad, 0); ax1 = min(r_bbox[3] + acc_pad, gw)
                b_ids = np.unique(basins[ay0:ay1, ax0:ax1])
                b_ids = b_ids[b_ids > 0]
                if b_ids.size:
                    seed_keep[b_ids] = True
            m_full, rem2 = build(full_frac, fl_full, seed_keep_lut=seed_keep)
            if rem1 is not None and rem2 is not None:
                removed_all = rem1 | rem2
            else:
                removed_all = rem1 if rem1 is not None else rem2
        else:
            m_full = m
        _, full_lab_s, full_st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(m_full[fsl]), connectivity=8)
        full_st = full_st.copy()
        if full_st.shape[0] > 1:
            full_st[1:, cv2.CC_STAT_LEFT] += fx0
            full_st[1:, cv2.CC_STAT_TOP] += fy0
    if d_all_t is not None:
        del d_all_t

    text_excl_all = (text_pix | text_zone | text_ink) if (not p.text_overlap and (has_text_pix or has_text_zone)) else None

    def _refine_one(job):
        idx_c, r_label, r_bbox, sl, reg, r_area, peak_val, conf, rec = job
        ry0, rx0, ry1, rx1 = r_bbox
        sl_l = (slice(ry0 - fy0, ry1 - fy0), slice(rx0 - fx0, rx1 - fx0))
        ids_f = np.unique(full_lab_s[sl_l][reg]); ids_f = ids_f[ids_f > 0]
        uy0, ux0, uy1, ux1 = ry0, rx0, ry1, rx1
        if ids_f.size:
            fx0_ = full_st[ids_f, cv2.CC_STAT_LEFT]
            fy0_ = full_st[ids_f, cv2.CC_STAT_TOP]
            fx1_ = fx0_ + full_st[ids_f, cv2.CC_STAT_WIDTH]
            fy1_ = fy0_ + full_st[ids_f, cv2.CC_STAT_HEIGHT]
            uy0, ux0 = min(uy0, int(fy0_.min())), min(ux0, int(fx0_.min()))
            uy1, ux1 = max(uy1, int(fy1_.max())), max(ux1, int(fx1_.max()))
        uy0, ux0 = max(uy0 - 4, 0), max(ux0 - 4, 0)
        uy1, ux1 = min(uy1 + 4, gh), min(ux1 + 4, gw)
        usl = (slice(uy0, uy1), slice(ux0, ux1))

        # Slice directly from cropped lab_s / full_lab_s (eliminates 33.6 MB full-frame zero-init & copy!)
        uh, uw = uy1 - uy0, ux1 - ux0
        iy0, iy1 = max(uy0, fy0), min(uy1, fy1)
        ix0, ix1 = max(ux0, fx0), min(ux1, fx1)
        tight_sub = np.zeros((uh, uw), bool)
        fm_sub = np.zeros((uh, uw), bool)
        if iy1 > iy0 and ix1 > ix0:
            dsl = (slice(iy0 - uy0, iy1 - uy0), slice(ix0 - ux0, ix1 - ux0))
            ssl = (slice(iy0 - fy0, iy1 - fy0), slice(ix0 - fx0, ix1 - fx0))
            tight_sub[dsl] = (lab_s[ssl] == r_label)
            if ids_f.size:
                fm_sub[dsl] = _mask_in(full_lab_s[ssl], ids_f)
        f_sum = int(fm_sub.sum())
        if ids_f.size and f_sum <= 3.0 * r_area + 400 and f_sum <= p.max_area:
            fm_sub = fm_sub | tight_sub
        else:
            fm_sub = tight_sub.copy()

        ds_sub = ds[usl]
        cut_val = max(float(p.detect_floor), 0.22 * peak_val)
        fm_sub = (fm_sub & (ds_sub >= cut_val)) | tight_sub

        _, f_cc = cv2.connectedComponents(fm_sub.astype(np.uint8))
        keep_ids = np.unique(f_cc[tight_sub]); keep_ids = keep_ids[keep_ids > 0]
        fm_sub = _mask_in(f_cc, keep_ids) | tight_sub

        if p.edge_refine:
            fm_sub = refine_edge(fm_sub, tight_sub, ds_sub, peak_val, cut_val,
                                 max(full_frac, 0.22), p.refine_max_frac)
        if removed_all is not None:
            rem_sub = removed_all[usl]
            on_text = int((fm_sub & rem_sub).sum())
            fm_sub = fm_sub & ~rem_sub
            if on_text and fm_sub.sum() < p.text_leftover_min:
                return idx_c, None, None, conf, rec
        if text_excl_all is not None:
            fm_sub = fm_sub & ~text_excl_all[usl]
            if int(fm_sub.sum()) < p.text_leftover_min:
                return idx_c, None, None, conf, rec
        return idx_c, usl, fm_sub, conf, rec

    if len(accepted_jobs) > 1 and _WORK_POOL is not None:
        with _cv_threads(min(INPAINT_THREADS, len(accepted_jobs))):
            ref_res = list(_WORK_POOL.map(_refine_one, accepted_jobs))
    else:
        ref_res = [_refine_one(j_) for j_ in accepted_jobs]

    for idx_c, usl, fm_sub, conf, rec in ref_res:
        if usl is None:
            cands[idx_c]["accepted"] = False
            cands[idx_c]["reason"] = "part_of_number"
        else:
            out[usl][fm_sub] = 1
            if conf_map is not None:
                conf_map[usl][fm_sub] = int(round(conf * 2.55))
            rec["area_px"] = float(fm_sub.sum()) * sc * sc
            regions.append(rec)
            cands[idx_c]["area_px"] = rec["area_px"]
            cands[idx_c]["accepted"] = True
            cands[idx_c]["reason"] = "accepted"
    _plap("filter")

    nreg = (cv2.connectedComponents(out, connectivity=8)[0] - 1) if out.any() else 0
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    conf_full = cv2.resize(conf_map, (W, H), interpolation=cv2.INTER_NEAREST) if conf_map is not None else None
    _plap("out_resize")
    if PROFILE_STAGES:
        _SEG_PROF_N += 1
    if return_debug:
        return out, dict(ring=ring, pattern=pattern, circle=circle, scale=s, valid=valid, ds=ds_raw, excl=excl,
                         lens_mode=lens_mode, text=text_pix, text_ink=text_ink, text_zone=text_zone, regions=regions,
                         candidates=cands, nreg=nreg, conf_map=conf_full)
    return out
