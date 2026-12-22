"""Segmentation outputs: highlight / debug images and region / candidate CSV rows."""
import cv2
import numpy as np
from common.image_io import write_image


def highlight(color, mask, alpha=0.4):
    ov = color.copy()
    ov[mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(ov, alpha, color, 1 - alpha, 0)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), max(2, color.shape[0] // 1500))
    return out


def debug_image(color, mask, dbg):
    H, W = mask.shape
    out = highlight(color, mask)
    if "text" in dbg:
        z = cv2.resize(dbg["text"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 0, 255), max(2, H // 1000))
    for key, col in (("ring", (255, 128, 0)), ("pattern", (0, 200, 0))):
        z = cv2.resize(dbg[key], (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, max(2, H // 1000))
    return out


REGION_COLS = ["image", "region_id", "cx", "cy", "x0", "y0", "x1", "y1", "area_px", "length_px", "width_px",
               "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class", "mode"]
CAND_COLS = ["image", "cand_id", "accepted", "reason", "cx", "cy", "area_px", "length_px", "width_px",
             "peak_darkness", "mean_darkness", "confidence_pct", "solidity", "class"]


def region_rows(name, regions):
    return [[name, i] + [round(r[k], 2) for k in ("cx", "cy", "x0", "y0", "x1", "y1", "area_px", "length_px", "width_px",
                                                  "peak_darkness", "mean_darkness", "confidence_pct", "solidity")]
            + [r["cls"], r["mode"]] for i, r in enumerate(regions, 1)]


def write_candidates(outd, stem, color, dbg):
    H, W = color.shape[:2]
    ds = cv2.resize(dbg["ds"], (W, H), interpolation=cv2.INTER_LINEAR)
    write_image(outd / "dark_pixels" / f"{stem}_darkness.png", np.clip(ds, 0, 255).astype(np.uint8), ".png")
    heat = cv2.applyColorMap(np.clip(ds * 2.55, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = np.clip(ds / 40.0, 0, 1)[..., None] * 0.7
    write_image(outd / "dark_pixels" / f"{stem}_darkmap.jpg", (color * (1 - a) + heat * a).astype(np.uint8), ".jpg")
    ov = color.copy()
    th = max(3, H // 700)
    rows = []
    for i, c in enumerate(dbg["candidates"], 1):
        rows.append([stem, i, int(c["accepted"]), c["reason"]] + [round(c[k], 2) for k in
                    ("cx", "cy", "area_px", "length_px", "width_px", "peak_darkness", "mean_darkness", "confidence_pct", "solidity")]
                    + [c["cls"]])
        col = (0, 200, 0) if c["accepted"] else (0, 220, 255)
        x0, y0, x1, y1 = (int(c[k]) for k in ("x0", "y0", "x1", "y1"))
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, th)
        cv2.putText(ov, str(i), (x0, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, H / 1800.0, col, th)
    write_image(outd / "dark_pixels" / f"{stem}_candidates.jpg", ov, ".jpg")
    return rows
