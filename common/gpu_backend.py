"""GPU (CuPy/PyTorch) backend + bit-identical chord morphology. Owns every runtime-rebound GPU global; other modules read them through this module."""
import threading
import cv2
import numpy as np
from common.numba_support import _HAS_NUMBA
from common.settings import INPAINT_THREADS


_GXP = None
_GPU_ON = False
_TORCH = None
_TORCH_F = None
_TORCH_DEV = None
_GPU_LOCK = threading.Lock()
_GPU_MIN_PIXELS = 150_000
_GPU_MIN_KERNEL = 21
_CPU_CHORD_MIN_KERNEL = 45
_KERNEL_ROWS_CACHE = {}
_GPU_GKERN_CACHE = {}
_GPU_G5X5 = None


class _TorchXP:
    def __init__(self, torch):
        self.t = torch
        self.dev = torch.device("cuda")
        self._dt = {np.dtype(np.uint8): torch.uint8, np.dtype(np.float32): torch.float32}
    def full(self, shape, value, dtype):
        return self.t.full(shape, value, dtype=self._dt[np.dtype(dtype)], device=self.dev)
    def empty(self, shape, dtype):
        return self.t.empty(shape, dtype=self._dt[np.dtype(dtype)], device=self.dev)
    def maximum(self, a, b, out=None):
        return self.t.maximum(a, b) if out is None else self.t.maximum(a, b, out=out)
    def minimum(self, a, b, out=None):
        return self.t.minimum(a, b) if out is None else self.t.minimum(a, b, out=out)
    def copy(self, a):
        return a.clone()
    def asarray(self, a):
        return self.t.from_numpy(np.ascontiguousarray(a)).to(self.dev)
    def asnumpy(self, a):
        return a.cpu().numpy()


class _CupyXP:
    def __init__(self, cp):
        self.cp = cp
    def full(self, shape, value, dtype):
        return self.cp.full(shape, value, dtype=dtype)
    def empty(self, shape, dtype):
        return self.cp.empty(shape, dtype=dtype)
    def maximum(self, a, b, out=None):
        return self.cp.maximum(a, b) if out is None else self.cp.maximum(a, b, out=out)
    def minimum(self, a, b, out=None):
        return self.cp.minimum(a, b) if out is None else self.cp.minimum(a, b, out=out)
    def copy(self, a):
        return a.copy()
    def asarray(self, a):
        return self.cp.asarray(a)
    def asnumpy(self, a):
        return self.cp.asnumpy(a)


class _NumpyXP:
    full = staticmethod(lambda shape, value, dtype: np.full(shape, value, dtype=dtype))
    empty = staticmethod(lambda shape, dtype: np.empty(shape, dtype=dtype))
    maximum = staticmethod(np.maximum)
    minimum = staticmethod(np.minimum)
    copy = staticmethod(lambda a: a.copy())
    asarray = staticmethod(np.asarray)
    asnumpy = staticmethod(np.asarray)


def _detect_gpu_backend():
    global _TORCH, _TORCH_F, _TORCH_DEV
    try:
        import torch
        import torch.nn.functional as F
        if torch.cuda.is_available():
            _TORCH = torch
            _TORCH_F = F
            _TORCH_DEV = torch.device("cuda")
    except Exception:
        pass
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return _CupyXP(cp), cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        pass
    if _TORCH is not None:
        return _TorchXP(_TORCH), _TORCH.cuda.get_device_name(0)
    return None, "neither CuPy nor PyTorch (CUDA) found"


def _gpu_gkern(ksize, sigma, axis):
    """Exact OpenCV 1D float32 Gaussian kernel cached on CUDA."""
    key = (int(ksize), round(float(sigma), 4), axis)
    k_t = _GPU_GKERN_CACHE.get(key)
    if k_t is None:
        k1 = cv2.getGaussianKernel(int(ksize), float(sigma), cv2.CV_32F).ravel()
        t = _TORCH.from_numpy(k1).to(_TORCH_DEV)
        k_t = t.view(1, 1, 1, -1) if axis == 1 else t.view(1, 1, -1, 1)
        _GPU_GKERN_CACHE[key] = k_t
    return k_t


def _gpu_gblur5_4d(x):
    """Exact single-kernel 5x5 sigma=1.0 GaussianBlur on CUDA (2 dispatches instead of 4)."""
    global _GPU_G5X5
    if _GPU_G5X5 is None:
        k1 = cv2.getGaussianKernel(5, 1.0, cv2.CV_32F).ravel()
        _GPU_G5X5 = _TORCH.from_numpy(np.outer(k1, k1).astype(np.float32)).to(_TORCH_DEV).view(1, 1, 5, 5)
    return _TORCH_F.conv2d(_TORCH_F.pad(x, (2, 2, 2, 2), mode="replicate"), _GPU_G5X5)


def _gpu_gblur_4d(x, sig_x, sig_y, ksize_x=0, ksize_y=0, periodic_x=False):
    """Exact separable GaussianBlur on CUDA matching cv2.GaussianBlur(..., BORDER_REPLICATE)."""
    F = _TORCH_F
    kx_sz = int(ksize_x) if ksize_x > 0 else (int(round(sig_x * 4.0 * 2.0 + 1.0)) | 1 if sig_x > 0 else 1)
    ky_sz = int(ksize_y) if ksize_y > 0 else (int(round(sig_y * 4.0 * 2.0 + 1.0)) | 1 if sig_y > 0 else 1)
    out = x
    if kx_sz > 1:
        px = kx_sz // 2
        if periodic_x and px < out.shape[3]:
            out = F.pad(out, (px, px, 0, 0), mode="circular")
        else:
            out = F.pad(out, (px, px, 0, 0), mode="replicate")
        out = F.conv2d(out, _gpu_gkern(kx_sz, sig_x, 1))
    if ky_sz > 1:
        py = ky_sz // 2
        out = F.pad(out, (0, 0, py, py), mode="replicate")
        out = F.conv2d(out, _gpu_gkern(ky_sz, sig_y, 0))
    return out


def _kernel_rows(kernel):
    key = (kernel.shape, kernel.tobytes())
    cached = _KERNEL_ROWS_CACHE.get(key)
    if cached is not None:
        return cached
    kh, kw = kernel.shape[:2]
    ay, ax = kh // 2, kw // 2
    rows = []
    for j in range(kh):
        nz = np.nonzero(kernel[j])[0]
        if nz.size == 0:
            continue
        cut = np.nonzero(np.diff(nz) > 1)[0] + 1
        for run in np.split(nz, cut):
            rows.append((j - ay, int(run[0]) - ax, int(run[-1]) - ax))
    if len(_KERNEL_ROWS_CACHE) < 256:
        _KERNEL_ROWS_CACHE[key] = rows
    return rows


def _morph_chord(xp, a, kernel, erode, npdt):
    op = xp.minimum if erode else xp.maximum
    H, W = a.shape
    rows = _kernel_rows(kernel)
    if not rows:
        return xp.copy(a)
    if np.issubdtype(npdt, np.integer):
        info = np.iinfo(npdt); border = int(info.max if erode else info.min)
    else:
        border = float("inf") if erode else float("-inf")
    Py = max(abs(r[0]) for r in rows)
    Px = max(max(abs(r[1]), abs(r[2])) for r in rows)
    ap = xp.full((H + 2 * Py, W + 2 * Px), border, dtype=npdt)
    ap[Py:Py + H, Px:Px + W] = a
    jmax = max(int(np.floor(np.log2(r[2] - r[1] + 1))) for r in rows)
    T = [ap]
    for j in range(1, jmax + 1):
        s = 1 << (j - 1)
        prev = T[-1]
        T.append(op(prev[:, :-s], prev[:, s:]))
    groups = {}
    for dy, lo, hi in rows:
        groups.setdefault((lo, hi), []).append(dy)
    hm = xp.empty((H + 2 * Py, W), dtype=npdt)
    out = None
    for (lo, hi), dys in groups.items():
        n = hi - lo + 1
        j = int(np.floor(np.log2(n)))
        t = T[j]
        c0 = Px + lo
        c1 = Px + hi - (1 << j) + 1
        op(t[:, c0:c0 + W], t[:, c1:c1 + W], out=hm)
        if len(dys) >= 4:
            dys_s = sorted(dys)
            runs = []
            ra = rb = dys_s[0]
            for d_ in dys_s[1:]:
                if d_ == rb + 1:
                    rb = d_
                else:
                    runs.append((ra, rb))
                    ra = rb = d_
            runs.append((ra, rb))
            for ra, rb in runs:
                rlen = rb - ra + 1
                if rlen >= 4:
                    seg_v = hm[Py + ra:Py + rb + H]
                    k_v = int(np.floor(np.log2(rlen)))
                    cur = seg_v
                    for jj in range(1, k_v + 1):
                        sv = 1 << (jj - 1)
                        cur = op(cur[:-sv], cur[sv:])
                    span = 1 << k_v
                    seg = op(cur[:H], cur[rlen - span:rlen - span + H])
                    if out is None:
                        out = seg
                    else:
                        op(out, seg, out=out)
                else:
                    for dy in range(ra, rb + 1):
                        seg = hm[Py + dy:Py + dy + H]
                        if out is None:
                            out = xp.copy(seg)
                        else:
                            op(out, seg, out=out)
        else:
            for dy in dys:
                seg = hm[Py + dy:Py + dy + H]
                if out is None:
                    out = xp.copy(seg)
                else:
                    op(out, seg, out=out)
    return out


def _backend_for(src, kernel):
    if src.ndim != 2 or src.dtype not in (np.uint8, np.float32):
        return None
    mk = min(kernel.shape[:2])
    if _GPU_ON and src.size >= _GPU_MIN_PIXELS and mk >= _GPU_MIN_KERNEL:
        return _GXP
    if src.size >= 16_000 and mk >= 31:
        return _NumpyXP
    return None


def _run_ops(xp, src, kernel, ops):
    if xp is not _NumpyXP:
        with _GPU_LOCK:
            if _TORCH is not None:
                with _TORCH.inference_mode():
                    d = xp.asarray(src)
                    for o in ops:
                        d = _morph_chord(xp, d, kernel, o == 'e', src.dtype)
                    return xp.asnumpy(d)
            d = xp.asarray(src)
            for o in ops:
                d = _morph_chord(xp, d, kernel, o == 'e', src.dtype)
            return xp.asnumpy(d)
    d = xp.asarray(src)
    for o in ops:
        d = _morph_chord(xp, d, kernel, o == 'e', src.dtype)
    return xp.asnumpy(d)


def _try_fast(src, kernel, ops):
    global _GPU_ON
    xp = _backend_for(src, kernel)
    if xp is None:
        return None
    try:
        return _run_ops(xp, src, kernel, ops)
    except Exception as e:
        if xp is not _NumpyXP:
            _GPU_ON = False
            print(f"[gpu] error ({e}) -> switching to CPU")
            return _try_fast(src, kernel, ops)
        return None


def gpu_init_backend(use_gpu=True, verbose=True):
    global _GPU_ON, _GXP
    _GPU_ON, _GXP = False, None
    if not use_gpu:
        if verbose: print(f"[gpu] disabled (CPU) | numba={'ON' if _HAS_NUMBA else 'OFF'} | threads={INPAINT_THREADS}")
        return False
    xp, info = _detect_gpu_backend()
    if xp is None:
        if verbose: print(f"[gpu] no usable GPU ({info}) -> running on CPU | numba={'ON' if _HAS_NUMBA else 'OFF'} | threads={INPAINT_THREADS}")
        return False
    try:
        rng = np.random.default_rng(0)
        ok = True
        for dt in (np.uint8, np.float32):
            a = (rng.random((600, 700)) * 255).astype(dt)
            b = (rng.random((600, 700)) > 0.97).astype(dt)
            for k in (9, 31, 40):
                K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                for arr in (a, b):
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'd'), cv2.dilate(arr, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'e'), cv2.erode(arr, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'de'), cv2.morphologyEx(arr, cv2.MORPH_CLOSE, K))
                    ok &= np.array_equal(_run_ops(xp, arr, K, 'ed'), cv2.morphologyEx(arr, cv2.MORPH_OPEN, K))
        if not ok:
            raise RuntimeError("GPU morphology differs from OpenCV")
        _GXP, _GPU_ON = xp, True
        if _TORCH is not None:
            with _GPU_LOCK, _TORCH.inference_mode():
                _t0 = _TORCH.zeros((1, 1, 32, 32), dtype=_TORCH.float32, device=_TORCH_DEV)
                _gpu_gblur_4d(_t0, 1.0, 1.0, 5, 5)
                _gpu_gblur5_4d(_t0)
        if verbose: print(f"[gpu] ON: {info} via {type(xp).__name__[1:-2]} (morph+RANSAC+smooth+polar) | numba={'ON' if _HAS_NUMBA else 'OFF'} | threads={INPAINT_THREADS}")
    except Exception as e:
        _GPU_ON, _GXP = False, None
        if verbose: print(f"[gpu] self-test failed ({e}) -> running on CPU")
    return _GPU_ON
