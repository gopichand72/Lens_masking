"""Halo growth around the segmented defect."""
import cv2
import numpy as np
from common.morphology import _mask_boxes_fast, _mask_in, _rect, _rr_box
from inpainting.fill import _smooth_fill
from inpainting.geometry import _box_rr_bounds, _dilate_bbox, _dilate_rect_bbox, _ell_odd
from common import gpu_backend as _gb


def _dilate_group_fast(mask_bool, k):
    H_, W_ = mask_bool.shape
    if max(H_, W_) < 1500 or k < 15:
        return cv2.dilate(mask_bool.astype(np.uint8), _rect(k)) > 0
    s_ = 4
    small = cv2.resize(mask_bool.astype(np.uint8), (max(1, W_ // s_), max(1, H_ // s_)), interpolation=cv2.INTER_AREA)
    small = (small > 0).astype(np.uint8)
    ks = max(3, int(np.ceil(k / s_)) | 1)
    small = cv2.dilate(small, _rect(ks))
    return cv2.resize(small, (W_, H_), interpolation=cv2.INTER_NEAREST) > 0


def _group_cc_bbox(mask_bool, k, need_labels=True):
    H_, W_ = mask_bool.shape
    r = k // 2 + 4
    boxes = _mask_boxes_fast(mask_bool, pad=r)
    if not boxes:
        return 1, (None if not need_labels else (0, 0, np.zeros((0, 0), np.int32))), np.zeros((1, 5), np.int32)
    y0 = min(b[0] for b in boxes)
    y1 = max(b[1] for b in boxes)
    x0 = min(b[2] for b in boxes)
    x1 = max(b[3] for b in boxes)
    dil = _dilate_group_fast(mask_bool[y0:y1, x0:x1], k).astype(np.uint8)
    n, lab_s, st_s, _ = cv2.connectedComponentsWithStats(dil)
    st = st_s.copy()
    if n > 1:
        st[1:, cv2.CC_STAT_LEFT] += x0
        st[1:, cv2.CC_STAT_TOP] += y0
    if not need_labels:
        return n, None, st
    return n, (y0, x0, lab_s), st


def _halo_one_crop(plane, hole, sl, circle, rim_band, inband_bounds, protect, ring, k, iters):
    y0, y1 = sl[0].start, sl[0].stop
    x0, x1 = sl[1].start, sl[1].stop
    if circle is not None and inband_bounds is not None:
        d_min, d_max = _box_rr_bounds(y0, y1, x0, x1, circle)
        if d_min > inband_bounds[0] and d_max < inband_bounds[1]:
            return sl, hole[sl]
    ho = hole[sl].copy()
    if circle is not None:
        rr_c = _rr_box(y0, y1, x0, x1, circle)
        zr = (rr_c >= -rim_band).astype(np.uint8) + (rr_c > rim_band).astype(np.uint8)
        sk = ((rr_c > inband_bounds[0]) & (rr_c < inband_bounds[1])) if inband_bounds is not None else np.zeros(ho.shape, bool)
    else:
        zr = np.zeros(ho.shape, np.uint8)
        sk = np.zeros(ho.shape, bool)
    if protect is not None:
        sk = sk | protect[sl]
    if sk[ho].all():
        return sl, ho
    ar = plane[sl].astype(np.float32)
    k_ring = _ell_odd(2 * ring + 1)
    gpu_cache = {} if (_gb._GPU_ON and _gb._TORCH is not None and ar.size >= 220_000) else None
    for _ in range(iters):
        rg = _dilate_bbox(ho, k_ring)
        add = np.zeros_like(ho)
        rg_d41 = None
        for z in np.unique(zr[ho]):
            cand_z = rg & ~ho & (zr == z) & ~sk
            if not cand_z.any():
                continue
            unk = rg | (zr != z)
            valid = ~unk
            n_val = int(valid.sum())
            if n_val < 500:
                continue
            fill = _smooth_fill(ar, valid, n_relax=4, gpu_cache=gpu_cache)
            # Exact identity: _smooth_fill sets fill[valid] == ar[valid], so (ar - fill)[near] is identically 0.0
            if n_val >= 2000:
                T = max(0.5 * k, 2.0)
            else:
                if rg_d41 is None:
                    rg_d41 = _dilate_rect_bbox(rg, 41)
                n_near = int((valid & rg_d41).sum())
                T = max((0.5 if n_near >= 200 else 2.0) * k, 2.0)
            add[cand_z] |= (ar[cand_z] - fill[cand_z]) < -T
        if not add.any():
            break
        ah = add | ho
        ys_a = np.flatnonzero(ah.any(axis=1))
        xs_a = np.flatnonzero(ah.any(axis=0))
        ay0, ay1 = int(ys_a[0]), int(ys_a[-1]) + 1
        ax0, ax1 = int(xs_a[0]), int(xs_a[-1]) + 1
        asl = (slice(ay0, ay1), slice(ax0, ax1))
        _, lab_a = cv2.connectedComponents(np.ascontiguousarray(ah[asl], dtype=np.uint8), connectivity=8)
        touched = np.unique(lab_a[ho[asl]]); touched = touched[touched > 0]
        add_sub = add[asl] & _mask_in(lab_a, touched)
        if not add_sub.any():
            break
        py0, py1 = max(ay0 - 1, 0), min(ay1 + 1, ho.shape[0])
        px0, px1 = max(ax0 - 1, 0), min(ax1 + 1, ho.shape[1])
        add_pad = np.zeros((py1 - py0, px1 - px0), np.uint8)
        add_pad[ay0 - py0:ay1 - py0, ax0 - px0:ax1 - px0] = add_sub
        ho[py0:py1, px0:px1] |= (cv2.dilate(add_pad, np.ones((3, 3), np.uint8)) > 0)
    return sl, ho
