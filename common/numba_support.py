"""Optional numba import (sets _HAS_NUMBA)."""
try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False
