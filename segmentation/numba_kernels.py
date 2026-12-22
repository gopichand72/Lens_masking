"""Numba kernels used by segmentation (with NumPy fallback)."""
import numpy as np
from common.numba_support import _HAS_NUMBA

if _HAS_NUMBA:
    from numba import njit


if _HAS_NUMBA:
    @njit(cache=True)
    def _seed_peaks_nb(seedlab, ds, sy, sx, nseed):
        pk = np.zeros(nseed, np.float32)
        for i in range(sy.size):
            y = sy[i]
            x = sx[i]
            l = seedlab[y, x]
            v = ds[y, x]
            if v > pk[l]:
                pk[l] = v
        return pk[1:]

    @njit(cache=True)
    def _grow_thresh_nb(ds, basins, tof):
        H, W = ds.shape
        out = np.zeros((H, W), np.uint8)
        for y in range(H):
            for x in range(W):
                b = basins[y, x]
                if b > 0 and ds[y, x] > tof[b]:
                    out[y, x] = 1
        return out
else:
    def _grow_thresh_nb(ds, basins, tof):
        return ((basins > 0) & (ds > tof[basins])).astype(np.uint8)

    # no numba: these kernels are only called behind `if _HAS_NUMBA:` guards
    _seed_peaks_nb = None
