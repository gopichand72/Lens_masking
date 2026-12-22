"""Numba JIT warm-up for inpainting kernels (runs before batch timing starts)."""
import numpy as np
from common.numba_support import _HAS_NUMBA
from inpainting.numba_kernels import _interp_rows_nb, _polar_feather_coords_nb, _rim_centroid_nb, _sample_nearest_win_nb, _sample_win_nb, _viterbi_dp


def warmup_inpainting_kernels():
    if _HAS_NUMBA:
        _c0 = np.zeros((5, 8), np.float32)
        _p0 = _viterbi_dp(_c0, 0.75)
        _rim_centroid_nb(np.arange(5, dtype=np.float32), _p0, _c0, np.zeros(8, bool), np.float32(1.0))
        _interp_rows_nb(np.zeros((4, 8), np.float32), np.ones((4, 8), bool), np.zeros((4, 8), bool), 0, np.float32(0.0))
        _sample_win_nb(np.zeros((4, 4), np.float32), 0, 4, 0, 4, 10, False, np.zeros(2, np.float32), np.zeros(2, np.float32), np.zeros(2, np.float32))
        _sample_nearest_win_nb(np.zeros((4, 4), bool), 0, 4, 0, 4, 10, False, np.zeros(2, np.float32), np.zeros(2, np.float32), np.zeros(2, bool))
        _polar_feather_coords_nb(np.zeros(2, np.int64), np.zeros(2, np.int64), np.float32(1.0), np.float32(1.0), np.float32(1.0), 0, 10, 10, np.zeros(10, np.float32), np.float32(0.0), np.float32(5.0), np.float32(1.0))
