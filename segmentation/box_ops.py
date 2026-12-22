"""Bounding-box / region-property helpers for segmentation."""
import cv2
import numpy as np
from common.morphology import _mask_boxes_fast
from segmentation.gpu_ops import _gmorph


def _mask_boxes_in_roi(mask_bool, roi_box, pad=0, merge_gap=0):
    """Like _mask_boxes_fast, scanning only roi_box=(y0,y1,x0,x1) and expanding boxes by pad in full coords."""
    ry0, ry1, rx0, rx1 = roi_box
    H, W = mask_bool.shape
    sub = mask_bool[ry0:ry1, rx0:rx1]
    boxes_l = _mask_boxes_fast(sub, pad=0, merge_gap=merge_gap)
    if not boxes_l:
        return []
    out = [[max(ry0 + y0 - pad, 0), min(ry0 + y1 + pad, H),
            max(rx0 + x0 - pad, 0), min(rx0 + x1 + pad, W)]
           for y0, y1, x0, x1 in boxes_l]
    if len(out) > 1:
        merged = True
        while merged:
            merged = False
            for i in range(len(out)):
                a = out[i]
                for j in range(i + 1, len(out)):
                    b = out[j]
                    if a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]:
                        out[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                        out.pop(j)
                        merged = True
                        break
                if merged:
                    break
    return [tuple(b) for b in out]


def _expand_merge_boxes(boxes, H, W, pad=0, merge_gap=0):
    """Expand a small list of (y0,y1,x0,x1) boxes by pad and merge any within merge_gap (0.02 ms)."""
    if not boxes:
        return []
    out = [[max(y0 - pad, 0), min(y1 + pad, H), max(x0 - pad, 0), min(x1 + pad, W)]
           for y0, y1, x0, x1 in boxes]
    g = int(merge_gap)
    if len(out) > 1:
        merged = True
        while merged:
            merged = False
            for i in range(len(out)):
                a = out[i]
                for j in range(i + 1, len(out)):
                    b = out[j]
                    if a[0] <= b[1] + g and b[0] <= a[1] + g and a[2] <= b[3] + g and b[2] <= a[3] + g:
                        out[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                        out.pop(j)
                        merged = True
                        break
                if merged:
                    break
    return [tuple(b) for b in out]


def _close_boxes_inplace(mask_u8, kernel, boxes):
    """Bit-identical in-place MORPH_CLOSE on precomputed disjoint padded boxes (no 4.2M allocation)."""
    for y0, y1, x0, x1 in boxes:
        sub = np.ascontiguousarray(mask_u8[y0:y1, x0:x1])
        mask_u8[y0:y1, x0:x1] = _gmorph(sub, cv2.MORPH_CLOSE, kernel)


def _close_boxes(mask_u8, kernel, roi_box=None):
    """Bit-identical to _gmorph_bbox(..., MORPH_CLOSE, kernel) on per-component boxes."""
    H, W = mask_u8.shape
    k = max(kernel.shape[:2])
    if roi_box is not None:
        boxes = _mask_boxes_in_roi(mask_u8 > 0, roi_box, pad=k + 2, merge_gap=2 * k + 4)
    else:
        boxes = _mask_boxes_fast(mask_u8 > 0, pad=k + 2, merge_gap=2 * k + 4)
    if not boxes:
        return np.zeros((H, W), np.uint8)
    out = np.zeros((H, W), np.uint8)
    for y0, y1, x0, x1 in boxes:
        sub = np.ascontiguousarray(mask_u8[y0:y1, x0:x1])
        out[y0:y1, x0:x1] |= _gmorph(sub, cv2.MORPH_CLOSE, kernel)
    return out


def _ell_axes_u8(comp_u8):
    """Exact skimage axis_major_length / axis_minor_length via OpenCV binary moments."""
    m = cv2.moments(comp_u8, binaryImage=True)
    m00 = m["m00"]
    if m00 <= 0.0:
        return 0.0, 0.0
    a = m["mu20"] / m00
    b = m["mu11"] / m00
    c = m["mu02"] / m00
    t = float(np.hypot(a - c, 2.0 * b))
    l1 = max(0.0, 0.5 * (a + c + t))
    l2 = max(0.0, 0.5 * (a + c - t))
    return 4.0 * float(np.sqrt(l1)), 4.0 * float(np.sqrt(l2))


def _euler_u8(comp_u8):
    """Exact 8-connected Euler number via OpenCV RETR_CCOMP contours."""
    padded = cv2.copyMakeBorder(comp_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    _, hier = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 1
    h = hier[0]
    return int((h[:, 3] < 0).sum()) - int((h[:, 3] >= 0).sum())


def _solidity_u8(comp_u8, area):
    if area <= 3:
        return 1.0
    padded = cv2.copyMakeBorder(comp_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 1.0
    hull = cv2.convexHull(np.vstack(cnts))
    buf = np.zeros_like(padded)
    cv2.fillConvexPoly(buf, hull, 1)
    hull_area = int(buf.sum())
    return min(1.0, area / hull_area) if hull_area > 0 else 1.0


def _fast_solidity(r, thr=None):
    v = getattr(r, "_sol_fast", None)
    if v is not None and (thr is None or abs(v - thr) > 0.06):
        return v
    if v is not None:
        return float(r.solidity)
    img = np.pad(np.ascontiguousarray(r.image, dtype=np.uint8), 1)
    area = int(img.sum())
    v = 1.0
    if area > 3:
        cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            hull = cv2.convexHull(np.vstack(cnts))
            buf = np.zeros_like(img)
            cv2.fillConvexPoly(buf, hull, 1)
            hull_area = int(buf.sum())
            if hull_area > 0:
                v = min(1.0, area / hull_area)
    try:
        r._sol_fast = v
    except Exception:
        pass
    if thr is not None and abs(v - thr) <= 0.06:
        return float(r.solidity)
    return v
