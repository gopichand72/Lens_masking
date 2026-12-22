#!/usr/bin/env python3
"""
generate_param_pdf.py — Automated Visual Parameter Sweep & Image-Only PDF Generator
for seg_v23_warmup.py.

Sweeps every parameter in seg_v23_warmup.Params on a real lens image, renders a
dark-navy engineering comparison card for each variable (matching the visual style
of the inpaint-halo-iters card), and combines all cards into one image-only PDF.

Usage:
    python generate_param_pdf.py
    python generate_param_pdf.py -i "D:\lens\18_shining spot 2 BF_Blue.bmp" -o lens_parameters_visual_guide.pdf
    python generate_param_pdf.py --params bg_k,detect_floor,inpaint_halo_iters,inpaint_feather
    python generate_param_pdf.py --save-pngs   # also save individual card PNGs in ./param_cards/
"""

import argparse
import copy
import os
import sys
import textwrap
import time
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import seg_v23_warmup as seg

# ======================================================================================
#  USER SETTINGS
# ======================================================================================
DEFAULT_IMAGE  = r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens\18_shining spot 2 BF_Blue.bmp"
DEFAULT_PDF    = "lens_parameters_visual_guide.pdf"
CARD_W, CARD_H = 1600, 900
USE_GPU        = True
SAVE_PNGS      = False
PNG_OUT_DIR    = "./param_cards"
# ======================================================================================

# Category mapping for titles & layout mode
# mode: "seg_global" (full lens + zoom), "seg_local" (zoom + full lens), "inpaint" (hole mask + inpainted), "save" (info/preview)
PARAM_CATEGORIES = {
    "work_size": ("WORKING RESOLUTION", "seg_global"),
    "pre_blur": ("BACKGROUND PRE-BLUR", "seg_local"),
    "bg_k": ("BACKGROUND MODELING", "seg_global"),
    "bg_down": ("BACKGROUND DOWNSCALING", "seg_global"),
    "bg_smooth": ("BACKGROUND SMOOTHING", "seg_global"),
    "norm_ref": ("DARKNESS NORMALIZATION", "seg_local"),
    "norm_floor": ("DARKNESS NORMALIZATION", "seg_local"),
    "roi_thr": ("USABLE FIELD ROI", "seg_global"),
    "edge_margin": ("USABLE FIELD ROI", "seg_global"),
    "ring_margin": ("LENS RIM EXCLUSION", "seg_global"),
    "inside_only": ("LENS RIM EXCLUSION", "seg_global"),
    "rim_inner": ("LENS RIM SHADING CUT", "seg_global"),
    "ring_min_cov": ("LENS RIM VALIDATION", "seg_global"),
    "pattern_area": ("DOT-PATTERN EXCLUSION", "seg_global"),
    "pattern_pad": ("DOT-PATTERN EXCLUSION", "seg_global"),
    "save_masks": ("OUTPUT EXPORT SETTINGS", "save"),
    "save_highlights": ("OUTPUT EXPORT SETTINGS", "save"),
    "save_dark_pixels": ("OUTPUT EXPORT SETTINGS", "save"),
    "save_inpaint_area": ("OUTPUT EXPORT SETTINGS", "save"),
    "save_summary": ("OUTPUT EXPORT SETTINGS", "save"),
    "save_timing": ("OUTPUT EXPORT SETTINGS", "save"),
}

# Custom curated sweep values (always includes default value)
CUSTOM_SWEEPS = {
    "work_size": [1024, 1536, 2048, 2560],
    "pre_blur": [0.5, 1.0, 2.0, 4.0],
    "bg_k": [51, 101, 151, 251],
    "bg_down": [1, 2],
    "bg_smooth": [5.0, 12.0, 20.0, 40.0],
    "norm_ref": [100.0, 150.0, 200.0, 250.0],
    "norm_floor": [30.0, 60.0, 90.0, 120.0],
    "roi_thr": [10.0, 30.0, 60.0, 100.0],
    "edge_margin": [10, 30, 60, 120],
    "ring_margin": [4, 9, 14, 28],
    "inside_only": [0, 1],
    "rim_inner": [0, 15, 30, 60],
    "ring_min_cov": [0.30, 0.60, 0.85, 0.98],
    "pattern_area": [50000, 150000, 250000, 500000],
    "pattern_pad": [0, 4, 8, 20],
    "smear_blur": [0.5, 1.0, 2.0, 4.0],
    "low": [0.5, 1.0, 4.0, 10.0],
    "high": [6.0, 12.0, 22.0, 35.0],
    "core_frac": [0.05, 0.12, 0.25, 0.40],
    "detect_floor": [10.0, 16.0, 22.0, 35.0],
    "detect_frac": [0.12, 0.25, 0.40, 0.55],
    "grow_floor": [3.0, 8.0, 16.0, 25.0],
    "grow_reach": [15, 35, 70, 140],
    "rim_regrow": [0, 10, 20, 40],
    "close_k": [3, 5, 9, 19],
    "min_area": [100, 250, 500, 1500],
    "streak_len": [60, 100, 150, 250],
    "streak_area": [200, 400, 600, 1200],
    "max_area": [5000, 20000, 60000, 150000],
    "min_len": [10, 20, 35, 70],
    "peak_min": [40.0, 55.0, 70.0, 95.0],
    "mean_min": [18.0, 28.0, 38.0, 55.0],
    "particle_mean": [50.0, 70.0, 85.0, 110.0],
    "particle_area": [400, 900, 1500, 3000],
    "round_max_aspect": [1.2, 1.6, 2.0, 3.0],
    "nolens_peak_min": [30.0, 45.0, 55.0, 80.0],
    "nolens_mean_min": [10.0, 16.0, 22.0, 40.0],
    "nolens_min_area": [400, 900, 1500, 3000],
    "nolens_core_frac": [0.05, 0.12, 0.25, 0.40],
    "faint_peak_min": [25.0, 32.0, 39.0, 55.0],
    "faint_mean_min": [12.0, 17.0, 22.0, 35.0],
    "faint_min_area": [80, 150, 250, 600],
    "faint_min_len": [10, 18, 25, 45],
    "faint_min_width": [5, 8, 11, 20],
    "faint_min_solidity": [0.50, 0.65, 0.80, 0.92],
    "faint_max_area": [3000, 8000, 15000, 35000],
    "faint_max_aspect": [4.0, 8.0, 12.0, 20.0],
    "faint_round_peak": [35.0, 45.0, 55.0, 75.0],
    "text_overlap": [False, True],
    "text_thr": [10.0, 15.0, 20.0, 35.0],
    "text_blob_max": [800, 1500, 2500, 5000],
    "text_cluster_n": [0, 2, 3, 5],
    "text_cluster_dist": [60, 100, 150, 250],
    "text_nb_radius": [50, 80, 110, 180],
    "text_nb_n": [2, 3, 5, 8],
    "text_nb_big": [1, 2, 3, 5],
    "text_nb_cv": [0.20, 0.30, 0.40, 0.70],
    "text_line_max_aspect": [1.8, 2.3, 2.8, 4.5],
    "text_line_max_ell_aspect": [0.0, 3.5, 6.0, 10.0],
    "text_line_peak_max": [70.0, 90.0, 110.0, 140.0],
    "text_protect_k": [5, 9, 13, 23],
    "text_group_compact": [60, 90, 115, 180],
    "text_line_thr": [0.0, 6.0, 12.0, 24.0],
    "text_leftover_min": [50, 100, 150, 400],
    "text_peak_max": [55.0, 70.0, 85.0, 115.0],
    "text_glyph_min": [40, 80, 120, 300],
    "text_glyph_max": [3000, 6000, 9000, 16000],
    "tear_ignore": [0, 1],
    "tear_thr": [25.0, 35.0, 45.0, 70.0],
    "tear_min_len": [25, 40, 60, 120],
    "tear_piece_len": [8, 12, 15, 30],
    "tear_group_len": [60, 100, 150, 300],
    "tear_group_gap": [10, 20, 30, 60],
    "tear_max_width": [5, 8, 10, 18],
    "tear_reach": [20, 45, 70, 130],
    "tear_overlap": [0.01, 0.03, 0.10, 0.25],
    "edge_refine": [0, 1],
    "refine_max_frac": [0.16, 0.22, 0.28, 0.40],
    "rim_hug_dist": [30, 60, 90, 150],
    "rim_hug_len": [100, 175, 250, 400],
    "rim_hug_peak": [60.0, 75.0, 90.0, 120.0],
    "spur_k": [0, 9, 15, 25],
    "conf_ref": [100.0, 125.0, 150.0, 200.0],
    "min_solidity": [0.15, 0.25, 0.35, 0.60],
    "max_excl_frac": [0.20, 0.35, 0.50, 0.80],
    "inpaint_grow": [0, 2, 4, 10],
    "inpaint_clone": [0, 1],
    "inpaint_clone_grow": [0, 3, 5, 12],
    "inpaint_clone_band": [4, 10, 20, 35],
    "inpaint_clone_lp": [0, 8, 16, 32],
    "inpaint_halo": [0, 1],
    "inpaint_halo_iters": [0, 1, 2, 4],
    "inpaint_halo_k": [1.2, 1.7, 2.1, 3.2],
    "inpaint_polar": [0, 1],
    "inpaint_polar_in": [40, 90, 140, 240],
    "inpaint_polar_out": [200, 500, 800, 1200],
    "inpaint_rim_track": [0, 1],
    "inpaint_grain": [0.0, 0.5, 1.0, 1.5],
    "inpaint_feather": [0, 4, 8, 20],
    "inpaint_method": ["smooth", "auto", "telea", "ns"],
    "inpaint_radius": [2, 4, 8, 14],
    "inpaint_blend_dist": [4.0, 14.0, 28.0, 45.0],
    "inpaint_rim_band": [4, 8, 14, 24],
    "inpaint_rim_zone": [30, 55, 80, 130],
    "inpaint_flatten": [0, 1],
    "inpaint_noise": [0, 1],
    "inpaint_noise_gain": [0.0, 0.5, 1.0, 2.0],
    "inpaint_margin": [30, 55, 80, 140],
    "inpaint_rim_bridge": [0, 10, 20, 40],
}


def get_category(name: str):
    if name in PARAM_CATEGORIES:
        return PARAM_CATEGORIES[name]
    if name.startswith("inpaint_"):
        return ("LENS DEFECT INPAINTING", "inpaint")
    if name.startswith("text_"):
        return ("ENGRAVED TEXT FILTERING", "seg_local")
    if name.startswith("tear_"):
        return ("SHARP TEAR EXCLUSION", "seg_local")
    if name.startswith("faint_"):
        return ("FAINT SMEAR CLASSIFICATION", "seg_local")
    if name.startswith("nolens_"):
        return ("NO-LENS PROFILE FILTERING", "seg_local")
    if name.startswith("rim_"):
        return ("RIM SHADING & REGROWTH", "seg_global")
    return ("SMEAR SEGMENTATION & FILTERING", "seg_local")


def load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_overlay(gray_u8, mask_u8, color_bgr=(60, 60, 255), alpha=0.45):
    bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR) if gray_u8.ndim == 2 else gray_u8.copy()
    m = mask_u8 > 0
    if m.any():
        ov = bgr.copy()
        ov[m] = color_bgr
        bgr = cv2.addWeighted(ov, alpha, bgr, 1.0 - alpha, 0)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = max(1, min(bgr.shape[:2]) // 180)
        cv2.drawContours(bgr, cnts, -1, (40, 40, 255), thick)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pick_defect_crop(gray_u8, mask_u8, dbg):
    """Pick a clean square zoom box around the most prominent defect (or lens rim if none)."""
    H, W = gray_u8.shape[:2]
    n, _, st, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), connectivity=8)
    if n > 1:
        # Pick largest defect component
        best_i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, _ = st[best_i]
        cx, cy = x + w // 2, y + h // 2
        side = max(w, h) * 2
        side = max(side, int(min(H, W) * 0.18))
        side = min(side, int(min(H, W) * 0.45))
    elif dbg and dbg.get("circle") is not None:
        s = dbg.get("scale", 1.0)
        ccx, ccy, cr = dbg["circle"]
        cx, cy = int((ccx + cr * 0.85) / s), int(ccy / s)
        side = int(min(H, W) * 0.25)
    else:
        cx, cy = W // 2, H // 2
        side = int(min(H, W) * 0.30)
    half = side // 2
    x0 = max(0, min(cx - half, W - side))
    y0 = max(0, min(cy - half, H - side))
    return (y0, min(H, y0 + side), x0, min(W, x0 + side))


def crop_and_resize(rgb, box, size_px):
    y0, y1, x0, x1 = box
    sub = rgb[y0:y1, x0:x1]
    return Image.fromarray(cv2.resize(sub, (size_px, size_px), interpolation=cv2.INTER_AREA))


def resize_square(rgb, size_px):
    return Image.fromarray(cv2.resize(rgb, (size_px, size_px), interpolation=cv2.INTER_AREA))


def draw_rounded_rect(draw, xy, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_card(param_name, help_text, default_val, category_title, mode, panels, summary_text):
    """
    Render a 1600x900 dark-navy technical engineering card matching the sample layout.
    panels: list of dicts:
        {
            "header": str,
            "subheader": str,
            "top_img": PIL.Image,
            "bot_img": PIL.Image | None,
            "badge": str,
            "badge_color": (r, g, b),
            "metric": str,
            "is_default": bool,
        }
    """
    img = Image.new("RGB", (CARD_W, CARD_H), (11, 22, 35))
    draw = ImageDraw.Draw(img)

    f_title = load_font(34, bold=True)
    f_sub   = load_font(17, bold=False)
    f_sub_b = load_font(17, bold=True)
    f_phdr  = load_font(18, bold=True)
    f_psub  = load_font(14, bold=False)
    f_badge = load_font(15, bold=True)
    f_met   = load_font(14, bold=False)
    f_sum   = load_font(16, bold=False)
    f_sum_b = load_font(16, bold=True)

    # Outer frame
    draw_rounded_rect(draw, (14, 14, CARD_W - 14, CARD_H - 14), 14, fill=(13, 27, 42), outline=(38, 72, 105), width=2)

    # Title banner
    pname_disp = param_name.upper().replace("_", "-")
    t1 = "EFFECT OF "
    t2 = pname_disp
    t3 = f" ON {category_title}"
    w1 = draw.textlength(t1, font=f_title)
    w2 = draw.textlength(t2, font=f_title)
    w3 = draw.textlength(t3, font=f_title)
    tx = (CARD_W - (w1 + w2 + w3)) / 2
    draw.text((tx, 28), t1, font=f_title, fill=(235, 244, 252))
    draw.text((tx + w1, 28), t2, font=f_title, fill=(86, 204, 242))
    draw.text((tx + w1 + w2, 28), t3, font=f_title, fill=(235, 244, 252))

    # Subtitle explanation box
    draw_rounded_rect(draw, (38, 82, CARD_W - 38, 134), 8, fill=(19, 39, 60), outline=(45, 86, 124), width=1)
    expl = f"Parameter Explanation: '{param_name}' (default = {default_val}) — {help_text}"
    expl_lines = textwrap.wrap(expl, width=128)[:2]
    ey = 96 if len(expl_lines) == 1 else 88
    for line in expl_lines:
        lw = draw.textlength(line, font=f_sub)
        draw.text(((CARD_W - lw) / 2, ey), line, font=f_sub, fill=(208, 226, 242))
        ey += 21

    # Panels grid
    n_p = len(panels)
    margin_x = 38
    gap_x = 18
    top_y = 150
    bot_y = 808
    pw = (CARD_W - 2 * margin_x - (n_p - 1) * gap_x) // n_p

    for idx, pnl in enumerate(panels):
        x0 = margin_x + idx * (pw + gap_x)
        x1 = x0 + pw
        is_def = pnl.get("is_default", False)
        border_col = (46, 204, 113) if is_def else (42, 78, 112)
        bg_col = (18, 40, 58) if is_def else (17, 34, 53)
        draw_rounded_rect(draw, (x0, top_y, x1, bot_y), 10, fill=bg_col, outline=border_col, width=2 if is_def else 1)

        # Panel header
        hdr = pnl["header"]
        hw = draw.textlength(hdr, font=f_phdr)
        draw.text((x0 + (pw - hw) / 2, top_y + 12), hdr, font=f_phdr,
                  fill=(110, 235, 165) if is_def else (232, 242, 250))
        sub = pnl["subheader"]
        sw = draw.textlength(sub, font=f_psub)
        draw.text((x0 + (pw - sw) / 2, top_y + 36), sub, font=f_psub, fill=(155, 185, 210))

        # Images inside panel (2 stacked square crops)
        avail_h = (bot_y - top_y) - 165
        img_sz = min(pw - 24, avail_h // 2 - 6)
        ix = x0 + (pw - img_sz) // 2
        iy1 = top_y + 62
        top_im = pnl["top_img"].resize((img_sz, img_sz), Image.Resampling.LANCZOS)
        img.paste(top_im, (ix, iy1))
        draw.rectangle((ix, iy1, ix + img_sz, iy1 + img_sz), outline=(65, 105, 140), width=1)

        if pnl.get("bot_img") is not None:
            iy2 = iy1 + img_sz + 10
            bot_im = pnl["bot_img"].resize((img_sz, img_sz), Image.Resampling.LANCZOS)
            img.paste(bot_im, (ix, iy2))
            draw.rectangle((ix, iy2, ix + img_sz, iy2 + img_sz), outline=(65, 105, 140), width=1)
            by_badge = iy2 + img_sz + 14
        else:
            by_badge = iy1 + img_sz + 18

        # Status badge
        btxt = pnl["badge"]
        bcol = pnl["badge_color"]
        bw = draw.textlength(btxt, font=f_badge)
        draw.text((x0 + (pw - bw) / 2, by_badge), btxt, font=f_badge, fill=bcol)

        # Metrics / caption
        met_lines = textwrap.wrap(pnl["metric"], width=max(24, pw // 8))[:3]
        my = by_badge + 24
        for ml in met_lines:
            mw = draw.textlength(ml, font=f_met)
            draw.text((x0 + (pw - mw) / 2, my), ml, font=f_met, fill=(190, 212, 232))
            my += 18

    # Bottom summary bar
    draw_rounded_rect(draw, (38, 822, CARD_W - 38, 872), 8, fill=(19, 39, 60), outline=(45, 86, 124), width=1)
    sum_lines = textwrap.wrap(f"Summary: {summary_text}", width=132)[:2]
    sy = 838 if len(sum_lines) == 1 else 828
    for sl in sum_lines:
        sw = draw.textlength(sl, font=f_sum)
        draw.text(((CARD_W - sw) / 2, sy), sl, font=f_sum, fill=(224, 238, 250))
        sy += 20

    return img


def get_sweep_values(field_obj):
    name = field_obj.name
    dval = field_obj.default
    if name in CUSTOM_SWEEPS:
        vals = list(CUSTOM_SWEEPS[name])
    elif isinstance(dval, bool):
        vals = [False, True]
    elif isinstance(dval, int):
        vals = sorted(set([max(0, dval // 2), dval, max(1, int(dval * 1.5)), max(2, dval * 2)]))
    elif isinstance(dval, float):
        vals = sorted(set([round(max(0.0, dval * 0.5), 3), dval, round(dval * 1.5, 3), round(dval * 2.0, 3)]))
    else:
        vals = [dval]
    if dval not in vals:
        vals.append(dval)
    return vals


def build_pdf(image_path: Path, out_pdf: Path, only_params=None, use_gpu=True, save_pngs=False):
    seg.gpu_init(use_gpu, verbose=True)
    loaded = seg.read_image_prepared(image_path, seg.Params().work_size, seg.Params().bg_k, seg.Params().pre_blur)
    if loaded is None:
        sys.exit(f"Could not read image: {image_path}")
    color, gray, is_gray, g_work, gb_p = loaded
    H, W = gray.shape[:2]
    print(f"[pdf] Loaded {image_path.name} ({W}x{H})")

    base_p = seg.Params()
    t0 = time.perf_counter()
    m_def, dbg_def = seg.segment(gray, base_p, return_debug=True, g_work=g_work, gb_p=gb_p)
    t_seg_def = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    clean_def, hole_def = seg.inpaint_from_segmentation(color, m_def, dbg_def, base_p, gray=gray, is_gray=is_gray, keep_gray=True)
    t_inp_def = (time.perf_counter() - t1) * 1000.0
    def_reg = dbg_def.get("nreg", 0)
    def_mpx = int(cv2.countNonZero(m_def))
    def_ipx = int(cv2.countNonZero(hole_def.view(np.uint8)))
    print(f"[pdf] Default baseline: {def_reg} regions, {def_mpx} mask px ({t_seg_def:.0f} ms), {def_ipx} inpaint px ({t_inp_def:.0f} ms)")

    crop_box = pick_defect_crop(gray, m_def, dbg_def)
    orig_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    orig_crop_im = crop_and_resize(orig_rgb, crop_box, 300)
    orig_full_im = resize_square(orig_rgb, 300)

    def_seg_ov = make_overlay(gray, m_def)
    def_seg_crop = crop_and_resize(def_seg_ov, crop_box, 300)
    def_seg_full = resize_square(def_seg_ov, 300)

    def_hole_ov = make_overlay(gray, hole_def.astype(np.uint8))
    def_hole_crop = crop_and_resize(def_hole_ov, crop_box, 300)
    clean_def_rgb = cv2.cvtColor(clean_def, cv2.COLOR_GRAY2RGB) if clean_def.ndim == 2 else cv2.cvtColor(clean_def, cv2.COLOR_BGR2RGB)
    def_inp_crop = crop_and_resize(clean_def_rgb, crop_box, 300)

    all_fields = list(fields(base_p))
    if only_params:
        wanted = {x.strip() for x in only_params.split(",") if x.strip()}
        all_fields = [f for f in all_fields if f.name in wanted]
        if not all_fields:
            sys.exit(f"No matching parameters found for: {only_params}")

    if save_pngs:
        Path(PNG_OUT_DIR).mkdir(parents=True, exist_ok=True)

    pages = []
    t_start = time.perf_counter()

    for idx_f, f in enumerate(all_fields, 1):
        name = f.name
        dval = f.default
        help_txt = f.metadata.get("help", "")
        cat_title, mode = get_category(name)
        sweep_vals = get_sweep_values(f)

        # Panel 0: Original Reference
        panels = [{
            "header": "ORIGINAL IMAGE",
            "subheader": f"Crop & Full View ({W}x{H})",
            "top_img": orig_crop_im if mode != "seg_global" else orig_full_im,
            "bot_img": orig_full_im if mode != "seg_global" else orig_crop_im,
            "badge": "RAW INPUT",
            "badge_color": (130, 195, 240),
            "metric": f"Reference lens image | Top: {'Defect Crop' if mode != 'seg_global' else 'Full Lens'}",
            "is_default": False,
        }]

        for vi, val in enumerate(sweep_vals):
            is_def = (val == dval)
            if is_def:
                badge, bcol = "OPTIMAL / DEFAULT", (72, 219, 132)
            elif len(sweep_vals) == 2:
                badge, bcol = ("ALTERNATE MODE", (245, 195, 68))
            elif vi == 0:
                badge, bcol = ("LOW / SENSITIVE", (242, 95, 92))
            elif vi == len(sweep_vals) - 1:
                badge, bcol = ("HIGH / EXTREME", (187, 134, 252))
            else:
                badge, bcol = ("MODERATE", (245, 195, 68))

            if mode == "save":
                top_im = def_seg_crop if val else orig_crop_im
                bot_im = def_inp_crop if name == "save_inpaint_area" else def_seg_full
                met = f"Writes output files to disk: {'ENABLED' if val else 'DISABLED'} (does not change algorithm)"
            elif mode == "inpaint":
                if is_def:
                    top_im, bot_im = def_hole_crop, def_inp_crop
                    ipx, dt_ms = def_ipx, t_inp_def
                else:
                    p_run = copy.copy(base_p)
                    setattr(p_run, name, val)
                    ti0 = time.perf_counter()
                    cl, ho = seg.inpaint_from_segmentation(color, m_def, dbg_def, p_run, gray=gray, is_gray=is_gray, keep_gray=True)
                    dt_ms = (time.perf_counter() - ti0) * 1000.0
                    ipx = int(cv2.countNonZero(ho.view(np.uint8)))
                    top_im = crop_and_resize(make_overlay(gray, ho.astype(np.uint8)), crop_box, 300)
                    cl_rgb = cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB) if cl.ndim == 2 else cv2.cvtColor(cl, cv2.COLOR_BGR2RGB)
                    bot_im = crop_and_resize(cl_rgb, crop_box, 300)
                met = f"Inpainted: {ipx:,} px | Time: {dt_ms:.0f} ms | Top: Mask, Bottom: Repaired"
            else:
                if is_def:
                    top_im = def_seg_full if mode == "seg_global" else def_seg_crop
                    bot_im = def_seg_crop if mode == "seg_global" else def_seg_full
                    nreg, mpx, dt_ms = def_reg, def_mpx, t_seg_def
                else:
                    p_run = copy.copy(base_p)
                    setattr(p_run, name, val)
                    ts0 = time.perf_counter()
                    # Recompute g_work/gb_p if work_size, bg_k, or pre_blur changed
                    use_cache = (name not in ("work_size", "bg_k", "pre_blur"))
                    m_r, d_r = seg.segment(
                        gray, p_run, return_debug=True,
                        g_work=(g_work if use_cache else None),
                        gb_p=(gb_p if use_cache else None),
                    )
                    dt_ms = (time.perf_counter() - ts0) * 1000.0
                    nreg = d_r.get("nreg", 0)
                    mpx = int(cv2.countNonZero(m_r))
                    ov = make_overlay(gray, m_r)
                    top_im = resize_square(ov, 300) if mode == "seg_global" else crop_and_resize(ov, crop_box, 300)
                    bot_im = crop_and_resize(ov, crop_box, 300) if mode == "seg_global" else resize_square(ov, 300)
                met = f"Regions: {nreg} | Mask: {mpx:,} px | Time: {dt_ms:.0f} ms"

            panels.append({
                "header": f"{name.upper().replace('_', '-')} = {val}",
                "subheader": "(Default)" if is_def else ("(Off)" if val in (0, False) else "(Test Value)"),
                "top_img": top_im,
                "bot_img": bot_im,
                "badge": badge,
                "badge_color": bcol,
                "metric": met,
                "is_default": is_def,
            })

        summary_txt = f"'{name}' default ({dval}) balances accuracy and speed on {image_path.name}. Tested values: {', '.join(str(v) for v in sweep_vals)}."
        card = render_card(name, help_txt, dval, cat_title, mode, panels, summary_txt)
        pages.append(card)
        if save_pngs:
            card.save(Path(PNG_OUT_DIR) / f"{idx_f:03d}_{name}.png")
        print(f"[{idx_f}/{len(all_fields)}] Rendered card for '{name}' ({len(sweep_vals)} values)", flush=True)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(str(out_pdf), "PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    elapsed = time.perf_counter() - t_start
    print(f"\nDone! Saved {len(pages)}-page image-only PDF to: {out_pdf.resolve()} ({elapsed:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description="Automated visual parameter sweep PDF generator for seg_v23_warmup.py")
    ap.add_argument("-i", "--input", default=DEFAULT_IMAGE, help="Path to a single reference lens image")
    ap.add_argument("-o", "--output", default=DEFAULT_PDF, help="Output PDF path")
    ap.add_argument("--params", default=None, help="Optional comma-separated subset of parameter names to render")
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=USE_GPU)
    ap.add_argument("--save-pngs", action=argparse.BooleanOptionalAction, default=SAVE_PNGS)
    args = ap.parse_args()

    build_pdf(Path(args.input), Path(args.output), only_params=args.params, use_gpu=args.gpu, save_pngs=args.save_pngs)


if __name__ == "__main__":
    main()
