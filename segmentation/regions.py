"""Connected-component region container, accept/reject reasons, edge refinement."""
import cv2
import numpy as np
from common.cv_utils import ell
from common.morphology import _mask_in
from segmentation.box_ops import _ell_axes_u8, _euler_u8, _fast_solidity


class _CCRegion:
    """Drop-in lazy proxy for skimage RegionProperties using OpenCV stats + moments/contours."""
    __slots__ = ("label", "area", "bbox", "slice", "centroid", "intensity_max", "intensity_mean",
                 "_comp_u8", "_maj", "_min", "_eul", "_sol", "_sol_fast", "_lab_sl")
    def __init__(self, lbl, area, y0, x0, y1, x1, cy, cx, imax, imean, comp_u8):
        self.label = lbl
        self.area = area
        self.bbox = (y0, x0, y1, x1)
        self.slice = (slice(y0, y1), slice(x0, x1))
        self.centroid = (cy, cx)
        self.intensity_max = imax
        self.intensity_mean = imean
        self._comp_u8 = comp_u8
        self._maj = self._min = self._eul = self._sol = self._sol_fast = None

    @property
    def image(self):
        return self._comp_u8 > 0

    @property
    def axis_major_length(self):
        if self._maj is None:
            self._maj, self._min = _ell_axes_u8(self._comp_u8)
        return self._maj

    @property
    def axis_minor_length(self):
        if self._min is None:
            self._maj, self._min = _ell_axes_u8(self._comp_u8)
        return self._min

    @property
    def euler_number(self):
        if self._eul is None:
            self._eul = _euler_u8(self._comp_u8)
        return self._eul

    @property
    def solidity(self):
        if self._sol is None:
            # Exact fallback to skimage only if _fast_solidity is within 0.06 of threshold
            from skimage.measure import regionprops as _rp
            self._sol = float(_rp(self._comp_u8)[0].solidity)
        return self._sol


def strong_reason(r, p, peak_min, mean_min, min_area):
    if r.area > p.max_area: return "too_big"
    if r.axis_major_length < p.min_len: return "too_short"
    if r.area < min_area and not (r.axis_major_length >= p.streak_len and r.area >= p.streak_area): return "too_small"
    if r.intensity_max < peak_min: return "peak_low"
    if r.intensity_max >= 131: return "peak intensity greater"
    if r.intensity_mean >= 110: return "mean  greater"
    if r.intensity_mean < min(mean_min, max(15.0, 0.30 * r.intensity_max)): return "mean_low"
    if _fast_solidity(r, p.min_solidity) < p.min_solidity: return "low_solidity"
    if r.area < p.particle_area and r.intensity_mean > p.particle_mean: return "black_particle"
    if r.area < 1200 and r.axis_major_length / max(r.axis_minor_length, 1) < p.round_max_aspect: return "round_dot"
    return None


def faint_reason(r, p):
    asp = r.axis_major_length / max(r.axis_minor_length, 1)
    if r.area > p.faint_max_area: return "too_big"
    if r.area < p.faint_min_area: return "too_small"
    if r.axis_major_length < p.faint_min_len: return "too_short"
    if r.axis_minor_length < p.faint_min_width: return "too_thin"
    if r.intensity_max < p.faint_peak_min: return "peak_low"
    if r.intensity_max >= 131: return "peak intensity greater"
    if r.intensity_mean >= 120: return "mean intensity greater"
    if r.intensity_mean < min(p.faint_mean_min, max(12.0, 0.30 * r.intensity_max)): return "mean_low"
    if _fast_solidity(r, p.faint_min_solidity) < p.faint_min_solidity: return "low_solidity"
    if asp > p.faint_max_aspect: return "too_elongated"
    if r.area < p.particle_area and r.intensity_mean > p.particle_mean: return "black_particle"
    if asp < 1.6 and r.intensity_max < p.faint_round_peak: return "faint_round"
    return None


def refine_edge(footprint, tight, ds, peak, floor, fmin, fmax):
    ys, xs = np.nonzero(footprint)
    if ys.size == 0:
        return footprint
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, ds.shape[0])
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, ds.shape[1])
    d = ds[y0:y1, x0:x1]
    fp = footprint[y0:y1, x0:x1]
    tt = tight[y0:y1, x0:x1]
    gm = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3))
    bypass = fp & tt
    k3 = np.ones((3, 3), np.uint8)
    best = None
    for f in np.arange(fmin, fmax + 1e-6, 0.04):
        mk = (((d > max(floor, f * peak)) | bypass) & fp).astype(np.uint8)
        n_, l_ = cv2.connectedComponents(mk)
        hit = np.unique(l_[tt]); hit = hit[hit > 0]
        if not hit.size:
            continue
        mk = _mask_in(l_, hit)
        edge = mk & ~(cv2.erode(mk.astype(np.uint8), k3) > 0)
        if edge.sum() < 20:
            continue
        sc = float(gm[edge].mean())
        if best is None or sc > best[0]:
            best = (sc, mk)
    if best is None:
        return footprint
    out = np.zeros_like(footprint)
    mk = cv2.morphologyEx(best[1].astype(np.uint8), cv2.MORPH_CLOSE, ell(5)) > 0
    out[y0:y1, x0:x1] = (mk | tt) & fp
    return out
