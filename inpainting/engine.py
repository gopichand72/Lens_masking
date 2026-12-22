"""Core inpainting engine _inpaint_neat_impl()."""
import time
import cv2
import numpy as np
from common.cv_utils import _cv_threads
from common.gpu_backend import _GPU_LOCK
from common.morphology import _as_u8, _dilate_boxes, _mask_boxes_fast, _rect, _rr_box
from common.numba_support import _HAS_NUMBA
from common.settings import INPAINT_THREADS, PROFILE_STAGES, _WORK_POOL
from inpainting.clone import _clone, _despeckle, _remap, _rim_xy
from inpainting.fill import _fill, _mad_sd
from inpainting.geometry import _box_rr_bounds, _dilate_bbox, _ell_odd, _nonzero_boxes, _rr_pts
from inpainting.halo import _group_cc_bbox, _halo_one_crop
from inpainting.numba_kernels import _polar_feather_coords_nb, _sample_nearest_win_nb, _sample_win_nb
from inpainting.planning import _plan_2d, _plan_polar
from inpainting.polar import _Polar
from inpainting.polar_fill import _apply_radial_crop, _polar_fill_one_win, _polar_grow, _radial_offset_prof
from inpainting.rim import _track_rim
from common import gpu_backend as _gb


_INP_PROF_SUM = {}
_INP_PROF_N = 0


def _inpaint_neat_impl(img, mask, circle=None, *,
                       grow=3, feather=5, halo=True, halo_k=2.5, halo_ring=5, halo_iters=4,
                       polar=True, polar_in=140, polar_out=800, polar_ramp=30, polar_sig_t=6.0, polar_sig_r=0.4, grain=1.0, rim_track=True, clone=True, clone_ring=4, clone_grow=5, clone_band=10, clone_lp=0,
                       method="auto", radius=4, blend_dist=14,
                       rim_band=8, rim_zone=60, flatten=True,
                       noise=True, noise_gain=1.0,
                       margin=80, px_scale=1.0, seed=0, return_hole=False, rim_grow=None, rim_off=None, protect=None):
    global _INP_PROF_N
    t_ip = time.perf_counter() if PROFILE_STAGES else 0.0
    def _ilap(k_):
        nonlocal t_ip
        if PROFILE_STAGES:
            n_ = time.perf_counter(); _INP_PROF_SUM[k_] = _INP_PROF_SUM.get(k_, 0.0) + (n_ - t_ip) * 1000.0; t_ip = n_

    arr = np.asarray(img)
    H, W = arr.shape[:2]
    s = float(px_scale)
    Pm = lambda v: int(round(v * s))
    grow, feather, radius, rim_band, rim_zone, margin = Pm(grow), Pm(feather), max(1, Pm(radius)), max(1, Pm(rim_band)), \
        max(5, Pm(rim_zone)), max(20, Pm(margin))
    halo_ring, polar_in, polar_out, polar_ramp = max(2, Pm(halo_ring)), Pm(polar_in), Pm(polar_out), max(1, Pm(polar_ramp))
    sig_t, sig_r = max(2.0, polar_sig_t * s), max(0.8, polar_sig_r * s)
    blend_dist = float(blend_dist) * s

    if isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (H, W):
        m = mask
    else:
        m = np.asarray(mask) > 0
        if m.ndim == 3:
            m = m.any(axis=2)
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return (arr.copy(), np.zeros((H, W), bool)) if return_hole else arr.copy()

    lum_src = arr if arr.ndim == 2 else arr.astype(np.float32).mean(axis=2)

    use_polar = bool(circle is not None and polar and polar_in + polar_out > 20)
    Pz = None
    hole = _dilate_boxes(m, _ell_odd(2 * grow + 1)) if grow > 0 else m.copy()
    hole_boxes0 = _mask_boxes_fast(hole)
    hy0, hx0 = _nonzero_boxes(hole, hole_boxes0)
    _ilap("grow")

    rho0 = rho1 = 0
    inband_bounds = None
    if use_polar:
        padp = halo_ring * halo_iters + int(3 * sig_r) + feather + polar_ramp + 12
        rh = _rr_pts(hy0, hx0, circle)
        rho0, rho1 = max(int(rh.min()) - padp, -polar_in), min(int(rh.max()) + padp, polar_out)
        if rho1 - rho0 >= 6:
            inband_bounds = (max(-polar_in, rho0) + 2, min(polar_out, rho1) - 2)
        else:
            use_polar = False

    if use_polar:
        if rim_off is not None:
            off = np.asarray(rim_off, dtype=np.float32)
        else:
            off = _track_rim(lum_src, hole, circle, max(10, Pm(30)), s,
                             dil_r=halo_ring * halo_iters + 1, hy=hy0, hx=hx0) if rim_track else None
        Pz = _Polar(circle, rho0, rho1, (H, W), off)
    _ilap("track_rim")

    # Upload lum_src once to VRAM for fast GPU F.grid_sample polar remapping (skips 100+ ms CPU cv2.remap!)
    lum_t = None
    if use_polar and _gb._GPU_ON and _gb._TORCH is not None:
        with _GPU_LOCK, _gb._TORCH.inference_mode():
            lum_t = _gb._TORCH.from_numpy(np.ascontiguousarray(lum_src)).to(_gb._TORCH_DEV).float().view(1, 1, H, W)

    polar_strip_cache = None
    if halo:
        if use_polar:
            lo_inb, hi_inb = inband_bounds
            hole_t = None
            if lum_t is not None:
                with _GPU_LOCK, _gb._TORCH.inference_mode():
                    hole_t = _gb._TORCH.from_numpy(_as_u8(hole)).to(_gb._TORCH_DEV).float().view(1, 1, H, W)
            Hg, polar_strip_cache = _polar_grow(Pz, lum_src, hole, hy0, hx0, sig_t, sig_r, halo_ring, halo_k, halo_iters,
                                                save_strips=(arr.ndim == 2), extra_pad=feather + 4, plane_t=lum_t, hole_t=hole_t)
            del hole_t
            cand_pad = halo_ring * halo_iters + 2
            cand_boxes = _mask_boxes_fast(hole, pad=cand_pad, merge_gap=2 * cand_pad)
            ys_l, xs_l = [], []
            k_cand = _rect(2 * halo_ring * halo_iters + 3)
            for cy0, cy1, cx0, cx1 in cand_boxes:
                h_sub = hole[cy0:cy1, cx0:cx1]
                c_sub = (cv2.dilate(_as_u8(h_sub), k_cand) > 0) & ~h_sub
                _nz_c = cv2.findNonZero(_as_u8(c_sub))
                if _nz_c is not None:
                    _pts_c = _nz_c.reshape(-1, 2)
                    ys_l.append(_pts_c[:, 1].astype(np.int64) + cy0)
                    xs_l.append(_pts_c[:, 0].astype(np.int64) + cx0)
            ys = np.concatenate(ys_l) if len(ys_l) > 1 else (ys_l[0] if ys_l else np.empty(0, np.int64))
            xs = np.concatenate(xs_l) if len(xs_l) > 1 else (xs_l[0] if xs_l else np.empty(0, np.int64))
            if ys.size:
                rr_c = _rr_pts(ys, xs, circle)
                in_c = (rr_c > lo_inb) & (rr_c < hi_inb)
                if in_c.any():
                    ys, xs = ys[in_c], xs[in_c]
                    u, v, _ = Pz.coords(ys.astype(np.float32), xs.astype(np.float32))
                    if _HAS_NUMBA:
                        hit = np.zeros(ys.size, bool)
                        v_c = np.clip(v, 0.0, float(Pz.Nr - 1))
                        for idx_g, r0_g, r1_g, per_g, H_g in Hg:
                            _sample_nearest_win_nb(H_g, int(idx_g[0]), idx_g.size, r0_g, r1_g - r0_g, Pz.Nt,
                                                   bool(per_g and idx_g.size == Pz.Nt and idx_g[0] == 0), u, v_c, hit)
                    else:
                        Hg_arr = np.zeros((Pz.Nr, Pz.Nt), bool)
                        for idx_g, r0_g, r1_g, _per_g, H_g in Hg:
                            Hg_arr[r0_g:r1_g, idx_g] = H_g
                        hit = Pz.sample_nearest(Hg_arr, u, v)
                    hole[ys[hit], xs[hit]] = True
        _ilap("polar_grow")

        n_h, _, st_h = _group_cc_bbox(hole, margin // 2 | 1, need_labels=False)
        # Exact early skip: filter out any crop whose hole pixels are 100% inside polar inband_bounds (zero 2D halo work!)
        sls = []
        for i in range(1, n_h):
            dy0_h, dy1_h = int(st_h[i, 1]), int(st_h[i, 1] + st_h[i, 3])
            dx0_h, dx1_h = int(st_h[i, 0]), int(st_h[i, 0] + st_h[i, 2])
            if circle is not None and inband_bounds is not None:
                d_min_u, d_max_u = _box_rr_bounds(dy0_h, dy1_h, dx0_h, dx1_h, circle)
                if d_min_u > inband_bounds[0] and d_max_u < inband_bounds[1]:
                    continue
                _nz_h2 = cv2.findNonZero(_as_u8(hole[dy0_h:dy1_h, dx0_h:dx1_h]))
                if _nz_h2 is None:
                    continue
                _pts_h2 = _nz_h2.reshape(-1, 2)
                rr_h2 = _rr_pts(_pts_h2[:, 1] + dy0_h, _pts_h2[:, 0] + dx0_h, circle)
                if ((rr_h2 > inband_bounds[0]) & (rr_h2 < inband_bounds[1])).all():
                    continue
            sls.append((slice(max(dy0_h - margin, 0), min(dy1_h + margin, H)),
                        slice(max(dx0_h - margin, 0), min(dx1_h + margin, W))))
        # LPT order: process largest 2D halo crops first!
        if len(sls) > 1:
            sls.sort(key=lambda s_: (s_[0].stop - s_[0].start) * (s_[1].stop - s_[1].start), reverse=True)
        if len(sls) > 1 and _WORK_POOL is not None:
            with _cv_threads(min(INPAINT_THREADS, len(sls))):
                futs_h = [_WORK_POOL.submit(_halo_one_crop, lum_src, hole, sl_, circle, rim_band,
                                            inband_bounds, protect, halo_ring, halo_k, halo_iters)
                          for sl_ in sls]
                for ft in futs_h:
                    sl_, ho_ = ft.result()
                    hole[sl_] |= ho_
        else:
            for sl_ in sls:
                _, ho_ = _halo_one_crop(lum_src, hole, sl_, circle, rim_band,
                                        inband_bounds, protect, halo_ring, halo_k, halo_iters)
                hole[sl_] |= ho_
        if protect is not None:
            hole &= ~protect
        _ilap("halo_2d")

    pad_f = (feather + 4) if feather > 0 else 1
    f_boxes = _mask_boxes_fast(hole, pad=pad_f, merge_gap=2 * pad_f)
    if not f_boxes:
        return (arr.copy(), np.zeros((H, W), bool)) if return_hole else arr.copy()
    ry0 = min(b[0] for b in f_boxes)
    ry1 = max(b[1] for b in f_boxes)
    rx0 = min(b[2] for b in f_boxes)
    rx1 = max(b[3] for b in f_boxes)
    rsl = (slice(ry0, ry1), slice(rx0, rx1))

    alpha_sub = np.zeros((ry1 - ry0, rx1 - rx0), np.float32)
    region = np.zeros((H, W), bool)
    gys_l, gxs_l = [], []
    if feather > 0:
        inv_f = np.float32(1.0 / float(feather + 1))
        def _feather_box(b_):
            cy0, cy1, cx0, cx1 = b_
            h_c = hole[cy0:cy1, cx0:cx1]
            dist_c = cv2.distanceTransform((~h_c).astype(np.uint8), cv2.DIST_L2, 3)
            a_c = np.clip(1.0 - dist_c * inv_f, 0.0, 1.0).astype(np.float32)
            a_c[h_c] = 1.0
            reg_c = a_c > 0
            nz_c = cv2.findNonZero(_as_u8(reg_c))
            if nz_c is not None:
                pts_c = nz_c.reshape(-1, 2)
                return cy0, cy1, cx0, cx1, a_c, reg_c, pts_c[:, 1].astype(np.int64) + cy0, pts_c[:, 0].astype(np.int64) + cx0
            return cy0, cy1, cx0, cx1, a_c, reg_c, None, None

        if len(f_boxes) > 1 and _WORK_POOL is not None:
            with _cv_threads(min(INPAINT_THREADS, len(f_boxes))):
                f_res = list(_WORK_POOL.map(_feather_box, f_boxes))
        else:
            f_res = [_feather_box(b_) for b_ in f_boxes]

        for cy0, cy1, cx0, cx1, a_c, reg_c, ly_g, lx_g in f_res:
            ly0, ly1 = cy0 - ry0, cy1 - ry0
            lx0, lx1 = cx0 - rx0, cx1 - rx0
            np.maximum(alpha_sub[ly0:ly1, lx0:lx1], a_c, out=alpha_sub[ly0:ly1, lx0:lx1])
            region[cy0:cy1, cx0:cx1] |= reg_c
            if ly_g is not None:
                gys_l.append(ly_g)
                gxs_l.append(lx_g)
    else:
        for cy0, cy1, cx0, cx1 in f_boxes:
            h_c = hole[cy0:cy1, cx0:cx1]
            alpha_sub[cy0 - ry0:cy1 - ry0, cx0 - rx0:cx1 - rx0] = h_c.astype(np.float32)
            region[cy0:cy1, cx0:cx1] = h_c
            nz_c = cv2.findNonZero(_as_u8(h_c))
            if nz_c is not None:
                pts_c = nz_c.reshape(-1, 2)
                gys_l.append(pts_c[:, 1].astype(np.int64) + cy0)
                gxs_l.append(pts_c[:, 0].astype(np.int64) + cx0)
    reg_sub = region[rsl]
    gys = np.concatenate(gys_l) if len(gys_l) > 1 else (gys_l[0] if gys_l else np.empty(0, np.int64))
    gxs = np.concatenate(gxs_l) if len(gxs_l) > 1 else (gxs_l[0] if gxs_l else np.empty(0, np.int64))
    pol_wins = []
    if use_polar:
        lo_b, hi_b = max(-polar_in, Pz.rho0 + 3), min(polar_out, Pz.rho0 + Pz.Nr - 4)
        if _HAS_NUMBA and gys.size:
            wpol_r, u_all, v_all, keep_w = _polar_feather_coords_nb(
                gys, gxs, np.float32(Pz.cx), np.float32(Pz.cy), np.float32(Pz.r),
                int(Pz.rho0), int(Pz.Nr), int(Pz.Nt), Pz.off,
                np.float32(lo_b), np.float32(hi_b), np.float32(1.0 / float(polar_ramp))
            )
            sel_p = wpol_r > 0
            sel_2d = wpol_r < 1.0
            need2d = np.zeros((H, W), bool)
            if sel_2d.any():
                need2d[gys[sel_2d], gxs[sel_2d]] = True
            if keep_w.any():
                pys, pxs, pw = gys[sel_p], gxs[sel_p], wpol_r[sel_p]
                pu, pv = u_all[sel_p], v_all[sel_p]
                if pys.size:
                    pol_wins = Pz.windows_from_uv(u_all[keep_w], v_all[keep_w], int(6 * sig_t) + 60, int(3 * sig_r) + 6)
            else:
                pys = pxs = pu = pv = pw = np.empty(0, np.int64)
        else:
            rv = _rr_pts(gys, gxs, circle)
            wpol_r = np.clip(np.minimum(rv - lo_b, hi_b - rv) / float(polar_ramp), 0, 1).astype(np.float32)
            sel_p = wpol_r > 0
            sel_2d = wpol_r < 1.0
            need2d = np.zeros((H, W), bool)
            if sel_2d.any():
                need2d[gys[sel_2d], gxs[sel_2d]] = True
            keep_w = (rv >= Pz.rho0 - 2) & (rv <= Pz.rho0 + Pz.Nr + 2)
            if keep_w.any():
                u_k, v_k, _ = Pz.coords(gys[keep_w].astype(np.float32), gxs[keep_w].astype(np.float32))
                sel_p_in_k = sel_p[keep_w]
                pys, pxs, pw = gys[sel_p], gxs[sel_p], wpol_r[sel_p]
                pu, pv = u_k[sel_p_in_k], v_k[sel_p_in_k]
                if pys.size:
                    pol_wins = Pz.windows_from_uv(u_k, v_k, int(6 * sig_t) + 60, int(3 * sig_r) + 6)
            else:
                pys = pxs = pu = pv = pw = np.empty(0, np.int64)
    else:
        pys = pxs = pu = pv = pw = np.empty(0, np.int64)
        need2d = region
    _ilap("feather_setup")

    planes = [arr] if arr.ndim == 2 else [arr[..., c] for c in range(arr.shape[2])]

    clone_plans = []
    if clone:
        lum_f = lum_src.astype(np.float32)
        rr_full = _rr_box(0, H, 0, W, circle) if circle is not None else None
        zone_full = ((rr_full >= -rim_band).astype(np.uint8) + (rr_full > rim_band).astype(np.uint8)) if rr_full is not None else np.zeros((H, W), np.uint8)
        hp_full = lum_f - cv2.GaussianBlur(lum_f, (0, 0), max(2.0, 3.0 * s))
        invalid = _dilate_bbox(hole, _rect(2 * Pm(2) + 1))
        if protect is not None:
            invalid |= protect
        invalid[:4], invalid[-4:], invalid[:, :4], invalid[:, -4:] = True, True, True, True
        rw = max(6, Pm(clone_ring))
        cg = min(Pm(clone_grow), feather)
        nC, labC, stC, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        lo_b = max(-polar_in, Pz.rho0 + 3) if use_polar else 0
        hi_b = min(polar_out, Pz.rho0 + Pz.Nr - 4) if use_polar else 0

        def _plan_one(i):
            x, y, w_, h_, area = stC[i]
            if area < 40:
                return None
            mp = rw + cg + 8
            y0, y1, x0, x1 = y - mp, y + h_ + mp, x - mp, x + w_ + mp
            if y0 < 4 or x0 < 4 or y1 > H - 4 or x1 > W - 4:
                return None
            comp0 = labC[y0:y1, x0:x1] == i
            comp = (cv2.dilate(comp0.astype(np.uint8), _ell_odd(2 * cg + 1)) > 0) if cg > 0 else comp0
            kind, shift = None, None
            if use_polar:
                rc = rr_full[y0:y1, x0:x1][comp0]
                if np.mean((rc > lo_b) & (rc < hi_b)) > 0.5:
                    kind = "p"
                    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    dxx, dyy = gx - Pz.cx, gy - Pz.cy
                    uu = np.mod(np.arctan2(dyy, dxx), 2 * np.pi) * (Pz.Nt / (2 * np.pi))
                    vrect = np.hypot(dxx, dyy) - Pz.r - Pz._off_at(uu)
                    comp = comp & (np.abs(vrect) > max(6.0 * s, 2.0 * Pm(clone_band)))
            if comp.sum() < 40:
                return None
            ring = (cv2.dilate(comp.astype(np.uint8), _ell_odd(2 * rw + 1)) > 0) & ~comp & ~invalid[y0:y1, x0:x1]
            if ring.sum() < 80:
                return None
            ys_c, xs_c = np.nonzero(comp)
            ys_c, xs_c = ys_c + y0, xs_c + x0
            if kind == "p":
                ys_r, xs_r = np.nonzero(ring)
                shift = _plan_polar(lum_f, hp_full, invalid, ys_c, xs_c, ys_r + y0, xs_r + x0, Pz, s)
            else:
                kind = "t"
                inv2 = invalid
                if circle is not None:
                    zc = int(np.bincount(zone_full[y0:y1, x0:x1][comp0]).argmax())
                    inv2 = invalid | (zone_full != zc)
                shift = _plan_2d(lum_f, hp_full, inv2, comp, ring, (y0, y1, x0, x1), s)
            return (y0, y1, x0, x1, comp, kind, shift[0], shift[1]) if shift is not None else None

        if nC > 2 and _WORK_POOL is not None:
            with _cv_threads(min(INPAINT_THREADS, nC - 1)):
                clone_plans = [p_ for p_ in _WORK_POOL.map(_plan_one, range(1, nC)) if p_ is not None]
        else:
            clone_plans = [p_ for i in range(1, nC) if (p_ := _plan_one(i)) is not None]
        del hp_full, lum_f, rr_full, zone_full

    n, gl, st = _group_cc_bbox(need2d, margin // 2 | 1, need_labels=True)
    _use_gys_idx = (gys.size == int(reg_sub.sum()))
    if _use_gys_idx:
        ly_all, lx_all = gys - ry0, gxs - rx0
    out_planes = []
    # Upload region once to VRAM for fast GPU F.grid_sample polar mask remapping
    reg_t = None
    if pol_wins and _gb._GPU_ON and _gb._TORCH is not None:
        with _GPU_LOCK, _gb._TORCH.inference_mode():
            reg_t = _gb._TORCH.from_numpy(_as_u8(region)).to(_gb._TORCH_DEV).float().view(1, 1, H, W)
    # LPT order: submit largest polar windows AND largest 2D crops first!
    pol_order = sorted(enumerate(pol_wins), key=lambda t: (t[1][2] - t[1][1]) * t[1][0].size, reverse=True) if len(pol_wins) > 1 else list(enumerate(pol_wins))
    crop_order = sorted(range(1, n), key=lambda i_: int(st[i_, 2]) * int(st[i_, 3]), reverse=True) if n > 2 else list(range(1, n))
    for plane in planes:
        if _use_gys_idx:
            pf_reg = plane[gys, gxs].astype(np.float32)
            res_sub = np.empty(reg_sub.shape, np.float32)
            res_sub[ly_all, lx_all] = pf_reg
        else:
            pf_reg = plane[rsl][reg_sub].astype(np.float32)
            res_sub = np.empty(reg_sub.shape, np.float32)
            res_sub[reg_sub] = pf_reg

        sc_arg = polar_strip_cache if (arr.ndim == 2 and polar_strip_cache) else None
        p_t_arg = lum_t if (arr.ndim == 2 and lum_t is not None) else None
        ip_strip = bool(len(planes) == 1 and len(pol_wins) == 1)
        n_crops = max(0, n - 1)
        n_par_tot = min(INPAINT_THREADS, len(pol_wins) + n_crops + (1 if (n > 1 and circle is not None and flatten) else 0))
        with _cv_threads(n_par_tot):
            # Launch polar fill windows IMMEDIATELY in LPT order (with OpenCV threads throttled!) so they overlap with _radial_offset_prof!
            pol_futs_early = []
            if pol_wins and _WORK_POOL is not None:
                pol_futs_early = [_WORK_POOL.submit(_polar_fill_one_win, Pz, plane, region, wi, w, sig_t, sig_r, grain, sc_arg, ip_strip, p_t_arg, reg_t)
                                  for wi, w in pol_order]

            prof = _radial_offset_prof(plane, circle, region, rim_zone, rim_band) if (n > 1 and circle is not None and flatten) else None

            def _fill_crop(i):
                x, y, w_, h_, _a = st[i]
                y0, y1, x0, x1 = max(y - margin, 0), min(y + h_ + margin, H), max(x - margin, 0), min(x + w_ + margin, W)
                sl = (slice(y0, y1), slice(x0, x1))
                fr = region[sl]
                p_crop = plane[sl].astype(np.float32)
                if circle is not None:
                    rr_c = _rr_box(y0, y1, x0, x1, circle)
                    zr = (rr_c >= -rim_band).astype(np.uint8) + (rr_c > rim_band).astype(np.uint8)
                    off_sub = _apply_radial_crop(rr_c, prof, rim_zone, rim_band) if prof is not None else None
                else:
                    zr = np.zeros(p_crop.shape, np.uint8)
                    off_sub = None
                ar = (p_crop - off_sub) if off_sub is not None else p_crop
                gy0, gx0, gl_s = gl
                own_all = np.zeros((y1 - y0, x1 - x0), bool)
                iy0, iy1 = max(y0, gy0), min(y1, gy0 + gl_s.shape[0])
                ix0, ix1 = max(x0, gx0), min(x1, gx0 + gl_s.shape[1])
                if iy1 > iy0 and ix1 > ix0:
                    own_all[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = (
                        need2d[iy0:iy1, ix0:ix1] & (gl_s[iy0 - gy0:iy1 - gy0, ix0 - gx0:ix1 - gx0] == i)
                    )
                crop_rng = np.random.default_rng(seed + i)
                updates = []
                for z in np.unique(zr[own_all]):
                    tgt = fr & (zr == z)
                    unknown = tgt | (zr != z) if circle is not None else tgt
                    if protect is not None:
                        unknown = unknown | protect[sl]
                    valid = ~unknown
                    if valid.sum() < 50:
                        unknown = tgt
                        valid = ~unknown
                        if valid.sum() < 50:
                            continue
                    fill = _fill(ar, valid, method, radius, blend_dist)
                    put = tgt & own_all
                    if noise and noise_gain > 0:
                        ty, tx = np.nonzero(tgt)
                        if ty.size:
                            ny0, ny1 = max(int(ty.min()) - 28, 0), min(int(ty.max()) + 29, ar.shape[0])
                            nx0, nx1 = max(int(tx.min()) - 28, 0), min(int(tx.max()) + 29, ar.shape[1])
                            nsl = (slice(ny0, ny1), slice(nx0, nx1))
                            val_n = valid[nsl]
                            d_in = cv2.distanceTransform(val_n.astype(np.uint8), cv2.DIST_L2, 3)
                            ringv = val_n & (d_in >= 3) & (d_in <= 25)
                            if ringv.sum() > 100:
                                ar_n = ar[nsl]
                                hp = ar_n - cv2.GaussianBlur(ar_n, (0, 0), 1.5)
                                sd = _mad_sd(hp[ringv])
                                nz = cv2.GaussianBlur(crop_rng.standard_normal(ar_n.shape, dtype=np.float32), (0, 0), 0.7)
                                nz *= np.float32(1.0 / max(float(nz.std()), 1e-6))
                                d_out = cv2.distanceTransform(unknown[nsl].astype(np.uint8), cv2.DIST_L2, 3)
                                fill[nsl] = fill[nsl] + nz * np.float32(sd * noise_gain) * np.clip(d_out * np.float32(1.0 / 3.0), 0.0, 1.0)
                    vals = (fill[put] + off_sub[put]) if off_sub is not None else fill[put]
                    updates.append((put, vals))
                return y0, x0, updates

            # Submit n_crops-1 to pool in LPT order and run the largest crop on main thread!
            if n_crops > 1 and _WORK_POOL is not None:
                crop_futs = [_WORK_POOL.submit(_fill_crop, i) for i in crop_order[1:]]
                crop_results = [_fill_crop(crop_order[0])] + [ft.result() for ft in crop_futs]
            else:
                crop_results = [_fill_crop(i) for i in crop_order]

            if pol_futs_early:
                pol_res = [ft.result() for ft in pol_futs_early]
            else:
                pol_res = [_polar_fill_one_win(Pz, plane, region, wi, w, sig_t, sig_r, grain, sc_arg, ip_strip, p_t_arg, reg_t)
                           for wi, w in enumerate(pol_wins)]

        for y0, x0, updates in crop_results:
            for put, vals in updates:
                _nz_p = cv2.findNonZero(_as_u8(put))
                if _nz_p is not None:
                    _pts_p = _nz_p.reshape(-1, 2)
                    res_sub[y0 + _pts_p[:, 1] - ry0, x0 + _pts_p[:, 0] - rx0] = vals

        if pol_res:
            if len(pol_res) == 1 and pol_res[0][0].size == Pz.Nt and pol_res[0][0][0] == 0:
                _, r0_w, r1_w, F_w = pol_res[0]
                nr_w = r1_w - r0_w
                v_l = np.clip(pv - r0_w, 0.0, nr_w - 1.0)
                u0 = np.floor(pu).astype(np.int64)
                v0 = np.minimum(np.floor(v_l).astype(np.int64), nr_w - 2)
                fu, fv = (pu - u0).astype(np.float32), (v_l - v0).astype(np.float32)
                u0 %= Pz.Nt
                u1 = (u0 + 1) % Pz.Nt
                pval = ((F_w[v0, u0] * (1 - fu) + F_w[v0, u1] * fu) * (1 - fv)
                        + (F_w[v0 + 1, u0] * (1 - fu) + F_w[v0 + 1, u1] * fu) * fv)
            elif _HAS_NUMBA:
                pval = np.zeros(pu.size, np.float32)
                pv_c = np.clip(pv, 0.0, float(Pz.Nr - 1))
                for idx, r0, r1, F_w in pol_res:
                    is_p = bool(idx.size == Pz.Nt and idx[0] == 0)
                    _sample_win_nb(F_w, int(idx[0]), idx.size, r0, r1 - r0, Pz.Nt, is_p, pu, pv_c, pval)
            else:
                F = np.zeros((Pz.Nr, Pz.Nt), np.float32)
                for idx, r0, r1, F_w in pol_res:
                    F[r0:r1, idx] = F_w
                pval = Pz.sample(F, pu, pv)
                del F
            ly, lx = pys - ry0, pxs - rx0
            res_sub[ly, lx] = pw * pval + (1.0 - pw) * res_sub[ly, lx]
        _ilap("fill_2d_polar")

        if clone_plans:
            pf_full = plane.astype(np.float32)
            base = pf_full.copy()
            base[rsl][reg_sub] = res_sub[reg_sub]
            done = np.zeros((H, W), bool)

            batches = []
            for plan in clone_plans:
                y0, y1, x0, x1 = plan[:4]
                placed = False
                for batch in batches:
                    if all(y1 <= by0 or y0 >= by1 or x1 <= bx0 or x0 >= bx1 for by0, by1, bx0, bx1, *_ in batch):
                        batch.append(plan)
                        placed = True
                        break
                if not placed:
                    batches.append([plan])

            def _exec_clone(plan):
                y0, y1, x0, x1, comp, kind, shift, rms = plan
                if kind == "p":
                    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    sx, sy = _rim_xy(Pz, gx, gy, shift)
                    src = _remap(pf_full, sx, sy, cv2.INTER_CUBIC)
                else:
                    dy, dx = shift
                    src = pf_full[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                src = _despeckle(src, 4 * rms + 2, s)
                try:
                    old = base[y0:y1, x0:x1].copy()
                    new = _clone(src, _despeckle(old, 4 * rms + 2, s), comp)
                    if clone_lp > 0:
                        sg = max(4.0, clone_lp * s)
                        new[comp] += (cv2.GaussianBlur(old, (0, 0), sg) - cv2.GaussianBlur(new, (0, 0), sg))[comp]
                    return (y0, y1, x0, x1, comp, new)
                except cv2.error:
                    return None

            for batch in batches:
                if len(batch) > 1 and _WORK_POOL is not None:
                    with _cv_threads(min(INPAINT_THREADS, len(batch))):
                        c_res = list(_WORK_POOL.map(_exec_clone, batch))
                else:
                    c_res = [_exec_clone(p_) for p_ in batch]
                for item in c_res:
                    if item is not None:
                        y0, y1, x0, x1, comp, new = item
                        base[y0:y1, x0:x1] = new
                        done[y0:y1, x0:x1] |= comp
            if done.any():
                d_sub = done[rsl]
                res_sub[d_sub] = base[rsl][d_sub]

        out_p = plane.copy()
        if _use_gys_idx:
            a_r = alpha_sub[ly_all, lx_all]
            blended = pf_reg * (1.0 - a_r) + res_sub[ly_all, lx_all] * a_r
            if np.issubdtype(plane.dtype, np.integer):
                info = np.iinfo(plane.dtype)
                blended = np.clip(np.rint(blended), info.min, info.max)
            out_p[gys, gxs] = blended.astype(plane.dtype)
        else:
            a_r = alpha_sub[reg_sub]
            blended = pf_reg * (1.0 - a_r) + res_sub[reg_sub] * a_r
            if np.issubdtype(plane.dtype, np.integer):
                info = np.iinfo(plane.dtype)
                blended = np.clip(np.rint(blended), info.min, info.max)
            out_p[rsl][reg_sub] = blended.astype(plane.dtype)
        out_planes.append(out_p)
        _ilap("blend")

    del lum_t, reg_t
    if PROFILE_STAGES:
        _INP_PROF_N += 1
    out = out_planes[0] if arr.ndim == 2 else np.stack(out_planes, axis=-1)
    return (out, region) if return_hole else out
