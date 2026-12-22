"""Numba JIT warm-up for segmentation kernels (runs before batch timing starts)."""
import numpy as np
from common.numba_support import _HAS_NUMBA
from segmentation.numba_kernels import _grow_thresh_nb, _seed_peaks_nb


def warmup_segmentation_kernels():
    if _HAS_NUMBA:
        _grow_thresh_nb(np.zeros((4, 4), np.float32), np.zeros((4, 4), np.int32), np.zeros(2, np.float32))
        _seed_peaks_nb(np.zeros((4, 4), np.int32), np.zeros((4, 4), np.float32), np.zeros(1, np.intp), np.zeros(1, np.intp), 2)
