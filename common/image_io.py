"""Image reading / writing / file discovery."""
from pathlib import Path
import sys
import cv2
import numpy as np
from common.settings import IMG_EXTS


def _to_gray_fast(color):
    if color.ndim == 2:
        return color, True
    c0 = cv2.extractChannel(color, 0)
    if (np.array_equal(color[::16, ::16, 0], color[::16, ::16, 1])
            and np.array_equal(color[::16, ::16, 0], color[::16, ::16, 2])):
        c1 = cv2.extractChannel(color, 1)
        if cv2.countNonZero(cv2.absdiff(c0, c1)) == 0:
            c2 = cv2.extractChannel(color, 2)
            if cv2.countNonZero(cv2.absdiff(c0, c2)) == 0:
                return c0, True
    return cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), False


def read_image_prepared(p, work_size, bg_k=151, pre_blur=2.0):
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        g = img
        is_gray = True
        color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        color = img[..., :3]
        g, is_gray = _to_gray_fast(color)
    H, W = g.shape
    s = work_size / max(H, W)
    g_work = cv2.resize(g, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    pad = int(bg_k)
    gp = cv2.copyMakeBorder(g_work, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    gb_p = cv2.GaussianBlur(gp, (0, 0), pre_blur)
    return color, g, is_gray, g_work, gb_p


def write_image(p, img, ext):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_PNG_COMPRESSION, 1] if ext == ".png" else [])
    if ok:
        buf.tofile(str(p))
    return ok


def collect_images(inp: Path, recursive: bool):
    if inp.is_file():
        if inp.suffix.lower() not in IMG_EXTS:
            sys.exit(f"Unsupported file type: {inp.suffix}")
        return [inp]
    if inp.is_dir():
        it = inp.rglob("*") if recursive else inp.iterdir()
        files = sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            sys.exit(f"No images found in {inp}")
        return files
    sys.exit(f"Input not found: {inp}")
