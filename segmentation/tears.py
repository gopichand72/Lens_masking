"""Thin tear / scratch line detection."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.morphology import _gdilate, _mask_in
from common.params import Params
from segmentation.box_ops import _ell_axes_u8
from segmentation.gpu_ops import _gdilate_bbox
from segmentation.text_detection import _bbox_of_ids


def _find_tears(g1_u8, bg_scale, ring, pat_d15, inner, p: Params, tear_ln_u8=None):
    if not p.tear_ignore:
        return None
    H, W = inner.shape
    if tear_ln_u8 is not None:
        ln = tear_ln_u8.copy()
    else:
        bh1 = cv2.morphologyEx(g1_u8, cv2.MORPH_BLACKHAT, ell(11)).astype(np.float32) * bg_scale
        ln = (bh1 > p.tear_thr).astype(np.uint8)
    if ring.any():
        ln[_gdilate_bbox(ring, ell(7)) > 0] = 0
    if pat_d15 is not None:
        ln[pat_d15] = 0
    ln[~inner] = 0
    n, ll, st, _ = cv2.connectedComponentsWithStats(ln, connectivity=8)
    if n <= 1:
        return None
    w = st[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
    h = st[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    a = st[1:, cv2.CC_STAT_AREA]
    ok = (a >= 25) & (2.1 * np.hypot(w, h) >= p.tear_piece_len)
    ok_ids = np.nonzero(ok)[0] + 1
    if ok_ids.size == 0:
        return None
    pieces = []
    for lbl in ok_ids:
        x0, y0, w_, h_ = int(st[lbl, 0]), int(st[lbl, 1]), int(st[lbl, 2]), int(st[lbl, 3])
        comp = ll[y0:y0 + h_, x0:x0 + w_] == lbl
        maj, mn_ax = _ell_axes_u8(comp.astype(np.uint8))
        if maj >= p.tear_piece_len and mn_ax <= p.tear_max_width:
            py, px = np.nonzero(comp)
            pieces.append((int(lbl), maj, y0 + int(py[0]), x0 + int(px[0])))
    keep_t = []
    if pieces:
        p_ids = [q[0] for q in pieces]
        py0, py1, px0, px1 = _bbox_of_ids(st, p_ids, H, W, pad=p.tear_group_gap + 2)
        psl = (slice(py0, py1), slice(px0, px1))
        pm_sub = _mask_in(ll[psl], p_ids).astype(np.uint8)
        _, gl_t = cv2.connectedComponents(_gdilate(pm_sub, ell(2 * p.tear_group_gap + 1)))
        groups = {}
        for lbl, maj, cy_, cx_ in pieces:
            gi = int(gl_t[cy_ - py0, cx_ - px0])
            if gi > 0:
                groups.setdefault(gi, []).append((lbl, maj))
        for members in groups.values():
            total = sum(m_[1] for m_ in members)
            longest = max(m_[1] for m_ in members)
            if longest >= p.tear_min_len or total >= p.tear_group_len:
                keep_t += [m_[0] for m_ in members]
    if keep_t:
        ty0, ty1, tx0, tx1 = _bbox_of_ids(st, keep_t, H, W, pad=p.tear_reach + 2)
        tsl = (slice(ty0, ty1), slice(tx0, tx1))
        tm_sub = _mask_in(ll[tsl], keep_t).astype(np.uint8)
        out_t = np.zeros((H, W), bool)
        out_t[tsl] = _gdilate(tm_sub, ell(2 * p.tear_reach + 1)) > 0
        return out_t
    return None
