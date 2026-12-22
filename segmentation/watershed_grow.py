"""Parallel watershed region growing."""
from skimage.segmentation import watershed
import cv2
import numpy as np
from common.cv_utils import ell
from common.morphology import _dilate_boxes
from common.settings import _WORK_POOL


def _fast_watershed(ds, seedlab, seed_bin, weak, grow_reach, sy, sx):
    reach = _dilate_boxes(seed_bin > 0, ell(2 * grow_reach + 1))
    ws_mask = (weak & reach) | (seedlab > 0)
    n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(ws_mask.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return np.zeros(ds.shape, np.int32)
    s_cc = cc_lab[sy, sx]
    s_lbl = seedlab[sy, sx]
    min_s = np.full(n_cc, 1 << 30, np.int32)
    max_s = np.zeros(n_cc, np.int32)
    np.minimum.at(min_s, s_cc, s_lbl)
    np.maximum.at(max_s, s_cc, s_lbl)

    lut = np.zeros(n_cc, np.int32)
    single = (max_s > 0) & (min_s == max_s)
    lut[single] = max_s[single]
    basins = lut[cc_lab]

    multi_ids = np.nonzero((max_s > 0) & (min_s < max_s))[0]
    if multi_ids.size > 1 and _WORK_POOL is not None:
        def _ws_one(cid):
            x0, y0, w, h, _ = cc_st[cid]
            sl = (slice(y0, y0 + h), slice(x0, x0 + w))
            cm = cc_lab[sl] == cid
            mk = np.where(cm, seedlab[sl], 0)
            return sl, cm, watershed(-ds[sl], markers=mk, mask=cm)
        for sl, cm, wb in _WORK_POOL.map(_ws_one, multi_ids):
            basins[sl][cm] = wb[cm]
    else:
        for cid in multi_ids:
            x0, y0, w, h, _ = cc_st[cid]
            sl = (slice(y0, y0 + h), slice(x0, x0 + w))
            cm = cc_lab[sl] == cid
            mk = np.where(cm, seedlab[sl], 0)
            wb = watershed(-ds[sl], markers=mk, mask=cm)
            basins[sl][cm] = wb[cm]
    return basins
