"""Engraved text / number detection."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.morphology import _gdilate, _mask_in
from common.params import Params
from segmentation.box_ops import _ell_axes_u8, _euler_u8


def _bbox_of_ids(st, ids, H, W, pad=0):
    arr = np.asarray(ids, dtype=np.int64)
    y0 = max(int(st[arr, cv2.CC_STAT_TOP].min()) - pad, 0)
    x0 = max(int(st[arr, cv2.CC_STAT_LEFT].min()) - pad, 0)
    y1 = min(int((st[arr, cv2.CC_STAT_TOP] + st[arr, cv2.CC_STAT_HEIGHT]).max()) + pad, H)
    x1 = min(int((st[arr, cv2.CC_STAT_LEFT] + st[arr, cv2.CC_STAT_WIDTH]).max()) + pad, W)
    return y0, y1, x0, x1


def find_text(ds, p: Params):
    H, W = ds.shape
    empty = np.zeros((H, W), bool)
    if p.text_cluster_n < 2:
        return empty, empty, empty
    mt = cv2.morphologyEx((ds > p.text_thr).astype(np.uint8), cv2.MORPH_CLOSE, ell(3))
    n, lab, st, cent = cv2.connectedComponentsWithStats(mt, connectivity=8)
    if n <= p.text_cluster_n:
        return empty, empty, empty
    w = st[1:, cv2.CC_STAT_WIDTH]
    h = st[1:, cv2.CC_STAT_HEIGHT]
    a = st[1:, cv2.CC_STAT_AREA]
    mx = np.maximum(h, w)
    mn = np.minimum(h, w)
    ok = (a >= p.text_glyph_min) & (a <= p.text_glyph_max) & (mx >= 20) & (mx <= 170) & (mn >= 10) \
        & (mx <= 3.5 * np.maximum(mn, 1))
    ok_ids = np.nonzero(ok)[0] + 1
    if ok_ids.size < p.text_cluster_n:
        return empty, empty, empty
    cand = []
    for lbl in ok_ids:
        x0, y0, w_, h_, area_ = (int(st[lbl, 0]), int(st[lbl, 1]), int(st[lbl, 2]), int(st[lbl, 3]), int(st[lbl, 4]))
        sl = (slice(y0, y0 + h_), slice(x0, x0 + w_))
        comp = lab[sl] == lbl
        if area_ / float(h_ * w_) > 0.80 and min(h_, w_) > 45 and _euler_u8(comp.astype(np.uint8)) >= 1:
            continue
        if float(ds[sl][comp].max()) > p.text_peak_max:
            continue
        cand.append((float(cent[lbl, 0]), float(cent[lbl, 1]), int(lbl), float(min(h_, w_))))
    if len(cand) < p.text_cluster_n:
        return empty, empty, empty
    c = np.array([(x, y) for x, y, _, _ in cand]); sz = np.array([q for *_, q in cand])
    keep = []
    for x, y, l, q in cand:
        near = (np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_cluster_dist) & (sz > q / 1.8) & (sz < q * 1.8)
        if int(near.sum()) >= p.text_cluster_n:
            keep.append(l)
    if not keep:
        return empty, empty, empty
    # Bit-identical bbox-only mask & dilations (~50x faster than full-frame _mask_in!)
    y0, y1, x0, x1 = _bbox_of_ids(st, keep, H, W, pad=42)
    sl_k = (slice(y0, y1), slice(x0, x1))
    t_sub = _mask_in(lab[sl_k], keep).astype(np.uint8)
    tp = np.zeros((H, W), bool); tp[sl_k] = _gdilate(t_sub, ell(15)) > 0
    tz = np.zeros((H, W), bool); tz[sl_k] = _gdilate(t_sub, ell(81)) > 0
    ink = np.zeros((H, W), bool); ink[sl_k] = cv2.dilate(t_sub, ell(5)) > 0
    return tp, tz, ink


def find_text_lines(g1_u8, bg_scale, ring, pat_d15, inner, ds, p: Params, txt_ln_u8=None, txt_ln_half_u8=None):
    H, W = ds.shape
    empty = np.zeros((H, W), bool)
    if p.text_cluster_n < 2 or p.text_line_thr <= 0:
        return empty, empty, empty
    if txt_ln_u8 is not None and txt_ln_half_u8 is not None:
        ln = txt_ln_u8.copy()
        bh_half_mask = txt_ln_half_u8
    else:
        bh = cv2.morphologyEx(g1_u8, cv2.MORPH_BLACKHAT, ell(9)).astype(np.float32) * bg_scale
        ln = (bh > p.text_line_thr).astype(np.uint8)
        bh_half_mask = (bh > p.text_line_thr * 0.5).astype(np.uint8)
    if ring.any():
        ln[cv2.erode(ring, ell(13)) > 0] = 0
    if pat_d15 is not None:
        ln[pat_d15] = 0
    ln[~inner] = 0
    ln = cv2.morphologyEx(ln, cv2.MORPH_CLOSE, ell(3))
    n, lab, st, cent = cv2.connectedComponentsWithStats(ln, connectivity=8)
    if n <= p.text_nb_n:
        return empty, empty, empty
    w = st[1:, cv2.CC_STAT_WIDTH]
    h = st[1:, cv2.CC_STAT_HEIGHT]
    a = st[1:, cv2.CC_STAT_AREA]
    mx = np.maximum(h, w)
    mn = np.minimum(h, w)
    ok = (a >= 30) & (a <= 4000) & (mx >= 10) & (mx <= 170) & (mn >= 4) \
        & (mx <= p.text_line_max_aspect * np.maximum(mn, 1))
    ok_ids = np.nonzero(ok)[0] + 1
    if ok_ids.size < p.text_nb_n:
        return empty, empty, empty
    cand = []
    for lbl in ok_ids:
        x0, y0, w_, h_, area_ = (int(st[lbl, 0]), int(st[lbl, 1]), int(st[lbl, 2]), int(st[lbl, 3]), int(st[lbl, 4]))
        sl = (slice(y0, y0 + h_), slice(x0, x0 + w_))
        comp = lab[sl] == lbl
        if float(ds[sl][comp].max()) > p.text_line_peak_max:
            continue
        comp_u8 = comp.astype(np.uint8)
        eul = _euler_u8(comp_u8)
        if area_ / float(h_ * w_) > 0.60 and eul >= 1:
            continue
        if p.text_line_max_ell_aspect > 0:
            maj, mn_ax = _ell_axes_u8(comp_u8)
            if maj / max(mn_ax, 1.0) > p.text_line_max_ell_aspect:
                continue
        cand.append((float(cent[lbl, 0]), float(cent[lbl, 1]), int(lbl), max(h_, w_) >= 18, eul < 1, float(max(h_, w_))))
    if len(cand) < p.text_nb_n:
        return empty, empty, empty
    c = np.array([(q_[0], q_[1]) for q_ in cand])
    szs = np.array([q_[5] for q_ in cand])
    bigall = np.array([q_[3] for q_ in cand])
    keep = []
    for i, (x, y, l, big, hole, sz_) in enumerate(cand):
        near = np.hypot(c[:, 0] - x, c[:, 1] - y) < p.text_nb_radius
        if int(near.sum()) < p.text_nb_n:
            continue
        bigm = near & bigall
        if int(bigm.sum()) < p.text_nb_big:
            continue
        sizes = szs[bigm]
        if sizes.std() / max(sizes.mean(), 1e-6) > p.text_nb_cv:
            continue
        ev = np.linalg.eigvalsh(np.cov(c[near].T))
        extent = 2.0 * float(np.sqrt(max(ev[1], 0.0)))
        if any(cand[j][4] for j in np.where(near)[0]) or extent <= p.text_group_compact:
            keep.append(l)
    if not keep:
        return empty, empty, empty
    # Bit-identical bbox-only mask, nearby_lines, raw_ink & dilations (~50x faster than full-frame _mask_in!)
    y0, y1, x0, x1 = _bbox_of_ids(st, keep, H, W, pad=47)
    sl_k = (slice(y0, y1), slice(x0, x1))
    t_sub = _mask_in(lab[sl_k], keep).astype(np.uint8)
    merged = np.zeros((H, W), bool); merged[sl_k] = _gdilate(t_sub, ell(91)) > 0
    nearby_sub = (cv2.dilate(t_sub, ell(7)) > 0) & (bh_half_mask[sl_k] > 0)
    ds_k = ds[sl_k]
    raw_ink_sub = (t_sub > 0) | (nearby_sub & (ds_k > 5) & (ds_k <= p.text_line_peak_max))
    ink = np.zeros((H, W), bool); ink[sl_k] = cv2.dilate(raw_ink_sub.astype(np.uint8), ell(5)) > 0
    tp = np.zeros((H, W), bool); tp[sl_k] = _gdilate(t_sub, ell(23)) > 0
    return tp, merged, ink
