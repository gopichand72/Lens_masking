"""Box / rounded-rect geometry helpers for inpainting."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.gpu_backend import _try_fast
from common.morphology import _as_u8, _gdilate, _mask_boxes_fast, _rect


def _gerode(src, kernel):
    r = _try_fast(src, kernel, 'e')
    return r if r is not None else cv2.erode(src, kernel)


def _dilate_bbox(mask_bool, kernel):
    H, W = mask_bool.shape
    ys = np.flatnonzero(mask_bool.any(axis=1))
    if ys.size == 0:
        return np.zeros((H, W), bool)
    xs = np.flatnonzero(mask_bool.any(axis=0))
    ry, rx = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
    y0, y1 = max(int(ys[0]) - ry, 0), min(int(ys[-1]) + ry + 1, H)
    x0, x1 = max(int(xs[0]) - rx, 0), min(int(xs[-1]) + rx + 1, W)
    sub = np.ascontiguousarray(mask_bool[y0:y1, x0:x1], dtype=np.uint8)
    dil = _gdilate(sub, kernel) > 0
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = dil
    return out


def _nonzero_boxes(mask_bool, boxes=None, pad=0):
    """Fast exact np.nonzero(mask_bool) scanning only active contour boxes (~2-4 ms vs 70 ms on 5120x5120)."""
    if boxes is None:
        boxes = _mask_boxes_fast(mask_bool, pad=pad)
    if not boxes:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    ys_l, xs_l = [], []
    for y0, y1, x0, x1 in boxes:
        ly, lx = np.nonzero(mask_bool[y0:y1, x0:x1])
        if ly.size:
            ys_l.append(ly + y0)
            xs_l.append(lx + x0)
    if not ys_l:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    if len(ys_l) == 1:
        return ys_l[0], xs_l[0]
    return np.concatenate(ys_l), np.concatenate(xs_l)


def _dilate_rect_bbox(mask_bool, k):
    """Bit-identical to cv2.dilate(mask_bool.astype(uint8), _rect(k)) > 0, cropped to active bbox."""
    H, W = mask_bool.shape
    ys = np.flatnonzero(mask_bool.any(axis=1))
    if ys.size == 0:
        return np.zeros((H, W), bool)
    xs = np.flatnonzero(mask_bool.any(axis=0))
    r = k // 2 + 1
    y0, y1 = max(int(ys[0]) - r, 0), min(int(ys[-1]) + r + 1, H)
    x0, x1 = max(int(xs[0]) - r, 0), min(int(xs[-1]) + r + 1, W)
    if (y1 - y0) * (x1 - x0) > 0.75 * H * W:
        return cv2.dilate(_as_u8(mask_bool), _rect(k)) > 0
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = cv2.dilate(_as_u8(mask_bool[y0:y1, x0:x1]), _rect(k)) > 0
    return out


def _dilate_boxes_intersect(src_bool, target_bool, kernel):
    """Bit-identical to target_bool & dilate(src_bool, kernel), dilating only src_bool defect boxes that intersect target_bool."""
    H, W = src_bool.shape
    ry, rx = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
    boxes = _mask_boxes_fast(src_bool, pad=max(ry, rx), merge_gap=max(kernel.shape[:2]))
    out = np.zeros((H, W), bool)
    if not boxes:
        return out
    for y0, y1, x0, x1 in boxes:
        t_sub = target_bool[y0:y1, x0:x1]
        if not t_sub.any():
            continue
        s_sub = np.ascontiguousarray(src_bool[y0:y1, x0:x1], dtype=np.uint8)
        out[y0:y1, x0:x1] |= t_sub & (_gdilate(s_sub, kernel) > 0)
    return out


def _ell_odd(k):
    return ell(max(1, int(k)) | 1)


def _rr_pts(ys, xs, circle):
    cx, cy, r = (np.float32(v) for v in circle)
    return np.hypot(xs.astype(np.float32) - cx, ys.astype(np.float32) - cy) - r


def _box_rr_bounds(y0, y1, x0, x1, circle):
    cx, cy, r = (float(v) for v in circle)
    nx = min(max(cx, float(x0)), float(x1 - 1))
    ny = min(max(cy, float(y0)), float(y1 - 1))
    d_min = float(np.hypot(nx - cx, ny - cy)) - r
    d_max = float(max(np.hypot(xx - cx, yy - cy) for xx in (x0, x1 - 1) for yy in (y0, y1 - 1))) - r
    return d_min, d_max
