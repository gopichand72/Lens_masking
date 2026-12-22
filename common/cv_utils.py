"""OpenCV helpers shared by segmentation and inpainting."""
from contextlib import contextmanager
from functools import lru_cache
import cv2
from common.settings import _CPU_COUNT


@contextmanager
def _cv_threads(n_workers):
    """Prevent OpenCV internal threads from oversubscribing cores during parallel ThreadPool blocks."""
    if n_workers <= 1:
        yield
        return
    prev = cv2.getNumThreads()
    per_w = max(1, _CPU_COUNT // max(n_workers, 1))
    cv2.setNumThreads(min(2, per_w))
    try:
        yield
    finally:
        cv2.setNumThreads(prev)


@lru_cache(maxsize=128)
def _ell_cached(k_int):
    k_arr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_int, k_int))
    k_arr.setflags(write=False)
    return k_arr


def ell(k):
    return _ell_cached(max(1, int(round(k))))
