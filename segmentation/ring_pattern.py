"""Lens rim ring + printed dot-pattern detection."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.gpu_backend import _GPU_LOCK, _GPU_MIN_PIXELS, _morph_chord
from common.morphology import _gdilate, _mask_in
from common.params import Params
from common.settings import _WORK_POOL
from segmentation.circle_fit import ransac_circle, refine_circle_angular
from segmentation.gpu_ops import _gmorph
from segmentation.text_detection import _bbox_of_ids
from common import gpu_backend as _gb


def find_ring_and_pattern(gbu, bg_scale, p: Params, pat_m_u8=None, line_u8=None, rim_cand_u8=None):
    H, W = gbu.shape
    big = max(H, W)
    if pat_m_u8 is None or line_u8 is None or rim_cand_u8 is None:
        bh_u8 = _gmorph(gbu, cv2.MORPH_BLACKHAT, ell(21))
        bh = bh_u8.astype(np.float32) * bg_scale
        pat_m_u8 = cv2.morphologyEx((bh > 6).astype(np.uint8), cv2.MORPH_CLOSE, ell(7))
        line_u8 = (bh > 11).astype(np.uint8)
        crowd_u16 = cv2.boxFilter(line_u8, cv2.CV_16U, (41, 41), normalize=False)
        rim_cand_u8 = ((line_u8 > 0) & (crowd_u16 < 925)).view(np.uint8)

    def _find_pattern():
        n, lab, st, _ = cv2.connectedComponentsWithStats(pat_m_u8, connectivity=8)
        pat_ids = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= p.pattern_area]
        pat = np.zeros((H, W), np.uint8)
        pat_d15 = None
        if pat_ids:
            pad_p = 61 + p.pattern_pad + 15 + 4
            y0, y1, x0, x1 = _bbox_of_ids(st, pat_ids, H, W, pad=pad_p)
            sub = (lab[y0:y1, x0:x1] == pat_ids[0]).astype(np.uint8) if len(pat_ids) == 1 else _mask_in(lab[y0:y1, x0:x1], pat_ids).astype(np.uint8)
            if _gb._GPU_ON and _gb._TORCH is not None and _gb._GXP is not None and sub.size >= _GPU_MIN_PIXELS:
                K61 = ell(61); Kpp = ell(2 * p.pattern_pad); K15 = ell(15)
                with _GPU_LOCK, _gb._TORCH.inference_mode():
                    d_s = _gb._GXP.asarray(sub)
                    d_s = _morph_chord(_gb._GXP, _morph_chord(_gb._GXP, d_s, K61, False, np.uint8), K61, True, np.uint8)
                    d_p = _morph_chord(_gb._GXP, d_s, Kpp, False, np.uint8)
                    d_p15 = _morph_chord(_gb._GXP, d_p, K15, False, np.uint8)
                    both = _gb._TORCH.stack([d_p, d_p15], dim=0).cpu().numpy()
                pat[y0:y1, x0:x1] = both[0]
                pat_d15 = np.zeros((H, W), bool)
                pat_d15[y0:y1, x0:x1] = both[1] > 0
            else:
                sub = _gmorph(sub, cv2.MORPH_CLOSE, ell(61))
                sub = _gdilate(sub, ell(2 * p.pattern_pad))
                pat[y0:y1, x0:x1] = sub
                pat_d15 = np.zeros((H, W), bool)
                pat_d15[y0:y1, x0:x1] = cv2.dilate(sub, ell(15)) > 0
        return pat, pat_d15

    f_pat = _WORK_POOL.submit(_find_pattern) if _WORK_POOL is not None else None

    ring = np.zeros((H, W), np.uint8)
    line = line_u8
    _nz = cv2.findNonZero(rim_cand_u8)
    circle = None
    if _nz is not None and _nz.shape[0] > 3000:
        pts_xy = _nz.reshape(-1, 2)
        circle = ransac_circle(pts_xy, 0.27 * big, 0.38 * big, tol=2.0)
        circle = refine_circle_angular(pts_xy, circle)
    if circle is not None:
        cx, cy, r = circle
        th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        hit = np.zeros(360, bool)
        cos_t, sin_t = np.cos(th), np.sin(th)
        for dr in range(-6, 7, 2):
            xi = np.round(cx + (r + dr) * cos_t).astype(int)
            yi = np.round(cy + (r + dr) * sin_t).astype(int)
            okp = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            hit[okp] |= line[yi[okp], xi[okp]] > 0
        if hit.mean() < p.ring_min_cov:
            circle = None
    if circle is not None:
        cx, cy, r = circle
        cv2.circle(ring, (int(round(cx)), int(round(cy))), int(round(r)), 1, thickness=2 * int(p.ring_margin))

    pattern, pat_d15 = f_pat.result() if f_pat is not None else _find_pattern()
    return ring, pattern, circle, pat_d15
