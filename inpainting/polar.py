"""Polar (rim-centred) coordinate transform class."""
import cv2
import numpy as np
from common.gpu_backend import _GPU_LOCK, _gpu_gblur_4d
from inpainting.geometry import _rr_pts
from common import gpu_backend as _gb


class _Polar:
    def __init__(self, circle, rho0, rho1, shape, off=None):
        self.H, self.W = shape
        cx, cy, r = (float(v) for v in circle)
        self.cx, self.cy, self.r, self.rho0 = cx, cy, r, int(rho0)
        self.circle = (cx, cy, r)
        self.Nt = int(round(2 * np.pi * r))
        self.Nr = int(rho1) - int(rho0) + 1
        self.off = np.zeros(self.Nt, np.float32) if off is None else off.astype(np.float32)
        th = np.arange(self.Nt, dtype=np.float32) * (2 * np.pi / self.Nt)
        self.cos_th = np.cos(th).astype(np.float32)
        self.sin_th = np.sin(th).astype(np.float32)

    def _grid(self, idx, r0, r1):
        rho = np.arange(r0, r1, dtype=np.float32)[:, None] + self.rho0 + self.off[idx][None, :]
        rr_g = self.r + rho
        mx = (self.cx + rr_g * self.cos_th[idx][None, :]).astype(np.float32)
        my = (self.cy + rr_g * self.sin_th[idx][None, :]).astype(np.float32)
        ins = (mx >= 0) & (mx <= self.W - 1) & (my >= 0) & (my <= self.H - 1)
        return mx, my, ins

    def _ensure_gpu_trig(self):
        if not hasattr(self, "_cos_t"):
            self._cos_t = _gb._TORCH.from_numpy(self.cos_th).to(_gb._TORCH_DEV)
            self._sin_t = _gb._TORCH.from_numpy(self.sin_th).to(_gb._TORCH_DEV)
            self._off_t = _gb._TORCH.from_numpy(self.off).to(_gb._TORCH_DEV)

    def _gpu_grid(self, idx, r0, r1):
        self._ensure_gpu_trig()
        idx_t = _gb._TORCH.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).to(_gb._TORCH_DEV)
        rho_t = _gb._TORCH.arange(r0, r1, dtype=_gb._TORCH.float32, device=_gb._TORCH_DEV).unsqueeze(1) + float(self.rho0) + self._off_t.index_select(0, idx_t).unsqueeze(0)
        rr_g = float(self.r) + rho_t
        mx = float(self.cx) + rr_g * self._cos_t.index_select(0, idx_t).unsqueeze(0)
        my = float(self.cy) + rr_g * self._sin_t.index_select(0, idx_t).unsqueeze(0)
        ins_t = (mx >= 0.0) & (mx <= float(self.W - 1)) & (my >= 0.0) & (my <= float(self.H - 1))
        gx = mx * (2.0 / float(self.W - 1)) - 1.0
        gy = my * (2.0 / float(self.H - 1)) - 1.0
        grid = _gb._TORCH.stack([gx, gy], dim=-1).unsqueeze(0)
        return grid, ins_t

    def strip_pair_win(self, img, mask_bool, idx, r0, r1, plane_t=None, mask_t=None, return_gpu_cache=False):
        if plane_t is not None and mask_t is not None and _gb._GPU_ON and _gb._TORCH is not None:
            F = _gb._TORCH_F
            with _GPU_LOCK, _gb._TORCH.inference_mode():
                grid, ins_t = self._gpu_grid(idx, r0, r1)
                S_t = F.grid_sample(plane_t, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
                H_t = F.grid_sample(mask_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True) > (8.0 / 255.0)
                gpu_cache = None
                if return_gpu_cache and S_t.numel() >= 80_000 and S_t.shape[2] >= 3:
                    sb = _gpu_gblur_4d(S_t, 1.0, 1.0)
                    g_t = _gb._TORCH.empty_like(sb)
                    g_t[:, :, 0, :] = (sb[:, :, 1, :] - sb[:, :, 0, :]).abs()
                    g_t[:, :, -1, :] = (sb[:, :, -1, :] - sb[:, :, -2, :]).abs()
                    g_t[:, :, 1:-1, :] = (0.5 * (sb[:, :, 2:, :] - sb[:, :, :-2, :])).abs()
                    gpu_cache = {"S_t": S_t, "g_t": g_t}
                S = S_t.squeeze(0).squeeze(0).cpu().numpy()
                ins = ins_t.cpu().numpy()
                H_m = H_t.squeeze(0).squeeze(0).cpu().numpy()
            return (S, ins, H_m, gpu_cache) if return_gpu_cache else (S, ins, H_m)
        mx, my, ins = self._grid(idx, r0, r1)
        H, W = img.shape
        x0 = max(int(np.floor(mx.min())) - 2, 0)
        x1 = min(int(np.ceil(mx.max())) + 3, W)
        y0 = max(int(np.floor(my.min())) - 2, 0)
        y1 = min(int(np.ceil(my.max())) + 3, H)
        if x0 == 0 and x1 == W and y0 == 0 and y1 == H:
            mx_s, my_s = mx, my
            img_sub = img if img.dtype == np.float32 else img.astype(np.float32)
            m_sub = mask_bool.astype(np.uint8) * 255
        else:
            mx_s = mx - np.float32(x0)
            my_s = my - np.float32(y0)
            img_sub = img[y0:y1, x0:x1]
            if img_sub.dtype != np.float32:
                img_sub = img_sub.astype(np.float32)
            m_sub = mask_bool[y0:y1, x0:x1].astype(np.uint8) * 255
        S = cv2.remap(img_sub, mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        H_m = cv2.remap(m_sub, mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8
        return (S, ins, H_m, None) if return_gpu_cache else (S, ins, H_m)

    def mask_only_win(self, mask_bool, idx, r0, r1, mask_t=None):
        if mask_t is not None and _gb._GPU_ON and _gb._TORCH is not None:
            F = _gb._TORCH_F
            with _GPU_LOCK, _gb._TORCH.inference_mode():
                grid, ins_t = self._gpu_grid(idx, r0, r1)
                H_t = F.grid_sample(mask_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True) > (8.0 / 255.0)
                ins = ins_t.cpu().numpy()
                H_m = H_t.squeeze(0).squeeze(0).cpu().numpy()
            return ins, H_m
        mx, my, ins = self._grid(idx, r0, r1)
        H, W = mask_bool.shape
        x0 = max(int(np.floor(mx.min())) - 2, 0)
        x1 = min(int(np.ceil(mx.max())) + 3, W)
        y0 = max(int(np.floor(my.min())) - 2, 0)
        y1 = min(int(np.ceil(my.max())) + 3, H)
        mx_s = mx - np.float32(x0) if (x0 or y0) else mx
        my_s = my - np.float32(y0) if (x0 or y0) else my
        m_sub = np.ascontiguousarray(mask_bool[y0:y1, x0:x1], dtype=np.uint8) * np.uint8(255)
        H_m = cv2.remap(m_sub, mx_s, my_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 8
        return ins, H_m

    def _off_at(self, u):
        u0 = np.floor(u).astype(np.int64)
        f = (u - u0).astype(np.float32)
        return self.off[u0 % self.Nt] * (1 - f) + self.off[(u0 + 1) % self.Nt] * f

    def coords(self, ys, xs):
        dx, dy = xs - self.cx, ys - self.cy
        rho = np.hypot(dx, dy) - self.r
        th = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        u = th * (self.Nt / (2 * np.pi))
        return u, rho - self.rho0 - self._off_at(u), rho

    def windows_from_uv(self, u, v, margin, rowpad, extra_col_pad=0):
        if u.size == 0:
            return []
        ui = np.rint(u).astype(np.int64) % self.Nt
        vi = np.clip(np.rint(v).astype(np.int64), 0, self.Nr - 1)
        cols = np.unique(ui)
        br = np.nonzero(np.diff(cols) > 2 * margin)[0]
        runs = list(zip(np.r_[cols[0], cols[br + 1]], np.r_[cols[br], cols[-1]]))
        if len(runs) > 1 and runs[0][0] + self.Nt - runs[-1][1] <= 2 * margin:
            last, first = runs.pop(), runs.pop(0)
            runs.append((last[0], first[1] + self.Nt))
        out = []
        for a, b in runs:
            m = max(margin, int(1.2 * (b - a + 1))) + int(extra_col_pad)
            if (b - a + 1) + 2 * m >= self.Nt:
                idx, periodic = np.arange(self.Nt), True
                rmin, rmax = int(vi.min()), int(vi.max())
            else:
                idx, periodic = np.arange(a - m, b + m + 1) % self.Nt, False
                if b >= self.Nt:
                    sel = (ui >= a) | (ui <= b - self.Nt)
                else:
                    sel = (ui >= a) & (ui <= b)
                rmin, rmax = int(vi[sel].min()), int(vi[sel].max())
            out.append((idx, max(rmin - rowpad - 2, 0), min(rmax + rowpad + 3, self.Nr), periodic))
        return out

    def windows_from_pts(self, ys, xs, margin, rowpad, extra_col_pad=0):
        if ys.size == 0:
            return []
        rr_m = _rr_pts(ys, xs, self.circle)
        keep = (rr_m >= self.rho0 - 2) & (rr_m <= self.rho0 + self.Nr + 2)
        if not keep.any():
            return []
        ys, xs = ys[keep], xs[keep]
        u, v, _ = self.coords(ys.astype(np.float32), xs.astype(np.float32))
        return self.windows_from_uv(u, v, margin, rowpad, extra_col_pad=extra_col_pad)

    def sample(self, F, u, v):
        v = np.clip(v, 0, self.Nr - 1)
        u0 = np.floor(u).astype(np.int64)
        v0 = np.minimum(np.floor(v).astype(np.int64), self.Nr - 2)
        fu, fv = (u - u0).astype(np.float32), (v - v0).astype(np.float32)
        u0 %= self.Nt
        u1 = (u0 + 1) % self.Nt
        return ((F[v0, u0] * (1 - fu) + F[v0, u1] * fu) * (1 - fv) + (F[v0 + 1, u0] * (1 - fu) + F[v0 + 1, u1] * fu) * fv)

    def sample_nearest(self, F, u, v):
        return F[np.clip(np.rint(v).astype(np.int64), 0, self.Nr - 1), np.rint(u).astype(np.int64) % self.Nt]
