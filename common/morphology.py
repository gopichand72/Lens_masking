"""Box / mask morphology helpers used by both segmentation and inpainting."""
import cv2
import numpy as np
from common.gpu_backend import _try_fast


def _gdilate(src, kernel):
    r = _try_fast(src, kernel, 'd')
    return r if r is not None else cv2.dilate(src, kernel)


def _as_u8(m):
    if m.dtype == np.bool_ and m.flags.c_contiguous:
        return m.view(np.uint8)
    if m.dtype == np.uint8 and m.flags.c_contiguous:
        return m
    return np.ascontiguousarray(m, dtype=np.uint8)


def _mask_boxes_fast(mask_bool, pad=0, merge_gap=0):
    """Return tight (y0, y1, x0, x1) boxes covering all True pixels in mask_bool via 1/4-scale contours (~2 ms on 5120x5120)."""
    H, W = mask_bool.shape
    m_u8 = _as_u8(mask_bool)
    if max(H, W) < 1024:
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        s_ = 1
        extra = pad + 1
    else:
        s_ = 4
        small = cv2.resize(m_u8, (max(1, W // s_), max(1, H // s_)), interpolation=cv2.INTER_AREA)
        sm = (small > 0).astype(np.uint8)
        if merge_gap > 0:
            ks = max(3, int(np.ceil(merge_gap / s_)) | 1)
            sm = cv2.dilate(sm, _rect(ks))
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        extra = pad + s_ + 1
    if not cnts:
        return []
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        y0 = max(y * s_ - extra, 0)
        y1 = min((y + h) * s_ + extra, H)
        x0 = max(x * s_ - extra, 0)
        x1 = min((x + w) * s_ + extra, W)
        boxes.append([y0, y1, x0, x1])
    if len(boxes) > 1:
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                a = boxes[i]
                for j in range(i + 1, len(boxes)):
                    b = boxes[j]
                    if a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]:
                        boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                        boxes.pop(j)
                        merged = True
                        break
                if merged:
                    break
    return [tuple(b) for b in boxes]


def _dilate_boxes(mask_bool, kernel):
    """Bit-identical to _dilate_bbox, running dilation only on 1/4-scale contour boxes (~10x faster on spread defects)."""
    H, W = mask_bool.shape
    ry, rx = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
    boxes = _mask_boxes_fast(mask_bool, pad=max(ry, rx), merge_gap=max(kernel.shape[:2]))
    if not boxes:
        return np.zeros((H, W), bool)
    m_u8 = _as_u8(mask_bool)
    out = np.zeros((H, W), np.uint8)
    for y0, y1, x0, x1 in boxes:
        sub = np.ascontiguousarray(m_u8[y0:y1, x0:x1])
        out[y0:y1, x0:x1] |= _gdilate(sub, kernel)
    return out > 0


def _dilate_on_target_bbox(src_bool, target_bool, kernel):
    """Return target_bool & dilate(src_bool, kernel) computed strictly on target_bool's padded bbox."""
    H, W = src_bool.shape
    ys = np.flatnonzero(target_bool.any(axis=1))
    if ys.size == 0:
        return np.zeros((H, W), bool)
    xs = np.flatnonzero(target_bool.any(axis=0))
    ry, rx = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
    ty0, ty1 = int(ys[0]), int(ys[-1]) + 1
    tx0, tx1 = int(xs[0]), int(xs[-1]) + 1
    sy0, sy1 = max(ty0 - ry, 0), min(ty1 + ry, H)
    sx0, sx1 = max(tx0 - rx, 0), min(tx1 + rx, W)
    sub = src_bool[sy0:sy1, sx0:sx1]
    if not sub.any():
        return np.zeros((H, W), bool)
    dil = _gdilate(np.ascontiguousarray(sub, dtype=np.uint8), kernel) > 0
    out = np.zeros((H, W), bool)
    oy0, ox0 = ty0 - sy0, tx0 - sx0
    out[ty0:ty1, tx0:tx1] = target_bool[ty0:ty1, tx0:tx1] & dil[oy0:oy0 + (ty1 - ty0), ox0:ox0 + (tx1 - tx0)]
    return out


def _mask_in(lab, ids):
    if len(ids) == 0:
        return np.zeros(lab.shape, bool)
    mx = int(lab.max())
    if mx <= 0:
        return np.zeros(lab.shape, bool)
    lut = np.zeros(mx + 1, bool)
    ids_arr = np.asarray(ids, dtype=np.int64)
    ids_arr = ids_arr[(ids_arr >= 0) & (ids_arr <= mx)]
    lut[ids_arr] = True
    return lut[lab]


def _filter_labels(lab, keep_mask):
    lut = np.zeros(len(keep_mask) + 1, dtype=lab.dtype)
    ids = np.nonzero(keep_mask)[0] + 1
    lut[ids] = ids
    return lut[lab]


def _fast_label(x, connectivity=2):
    return cv2.connectedComponents(np.ascontiguousarray(x, dtype=np.uint8), connectivity=8)[1]


def _rect(k):
    k = max(1, int(k)) | 1
    return np.ones((k, k), np.uint8)


def _rr_box(y0, y1, x0, x1, circle):
    cx, cy, r = (np.float32(v) for v in circle)
    dy2 = (np.arange(y0, y1, dtype=np.float32) - cy) ** 2
    dx2 = (np.arange(x0, x1, dtype=np.float32) - cx) ** 2
    return np.sqrt(dy2[:, None] + dx2[None, :]) - r
