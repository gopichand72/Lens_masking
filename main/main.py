#!/usr/bin/env python3
# main.py - entry point. Pulls the functions from segmentation/ and inpainting/ and runs the batch.
# Edit USER SETTINGS in common/settings.py (or pass command-line options; see --help).
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import json
import sys
import time
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root -> common/, segmentation/, inpainting/

from common.image_io import collect_images, read_image_prepared, write_image
from common.settings import BACKGROUND_IO, HIGHLIGHT_EXT, INPAINT_EXT, INPUT_PATH, MAX_PENDING_WRITES, OUTPUT_PATH, PROFILE_STAGES, RECURSIVE, RUN_INPAINT, SAVE_DEBUG, USE_GPU, _WORK_POOL
from common.stopwatch import _Stopwatch
from inpainting import inpaint_from_segmentation
from inpainting.engine import _INP_PROF_SUM
from main.cli import add_param_args, build_params
from main.runtime import gpu_init
from segmentation import CAND_COLS, REGION_COLS, debug_image, highlight, region_rows, segment, write_candidates
from segmentation.segmenter import _SEG_PROF_SUM
from segmentation import segmenter as _seg_run
from inpainting import engine as _inp_engine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default=INPUT_PATH)
    ap.add_argument("-o", "--output", default=OUTPUT_PATH)
    ap.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=RECURSIVE)
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=USE_GPU)
    ap.add_argument("--highlight-ext", default=HIGHLIGHT_EXT, choices=[".bmp", ".jpg", ".png"])
    ap.add_argument("--inpaint-ext", default=INPAINT_EXT, choices=[".bmp", ".jpg", ".png"])
    ap.add_argument("--no-inpaint", action="store_true")
    ap.add_argument("--save-debug", action=argparse.BooleanOptionalAction, default=SAVE_DEBUG)
    ap.add_argument("--config", help="JSON file with parameter values")
    ap.add_argument("--save-config", help="write effective parameters to JSON and exit")
    add_param_args(ap.add_argument_group("sensitivity / size / inpaint parameters"))
    a = ap.parse_args()

    params = build_params(a)
    if a.save_config:
        with open(a.save_config, "w", encoding="utf-8") as fh:
            json.dump(asdict(params), fh, indent=2)
        print(f"Parameters written to {a.save_config}")
        return
    if not a.input:
        ap.error("-i/--input is required")

    gpu_init(a.gpu)
    inp, outd = Path(a.input), Path(a.output)
    files = collect_images(inp, a.recursive)
    do_inpaint = RUN_INPAINT and not getattr(a, "no_inpaint", False)
    P_ = params
    subs = (["masks"] if P_.save_masks else []) + (["highlights"] if P_.save_highlights else []) \
        + (["dark_pixels"] if P_.save_dark_pixels else []) + (["debug"] if a.save_debug else []) \
        + (["inpainted"] if do_inpaint else [])
    outd.mkdir(parents=True, exist_ok=True)
    for sub in subs:
        (outd / sub).mkdir(parents=True, exist_ok=True)

    PHASES = ["read", "segmentation", "saving", "inpaint", "inpaint_save"]
    TIME_COLS = ["image", "width", "height", "regions", "mask_pixels", "inpainted_pixels",
                 "read_s", "segmentation_s", "saving_s", "inpaint_s", "inpaint_save_s", "other_s", "total_s",
                 "ms_per_mask_pixel", "us_per_inpainted_pixel", "status"]
    rows, all_regions, all_cands, timing = [], [], [], []
    t_batch = time.perf_counter()

    io_pool = ThreadPoolExecutor(max_workers=3)
    io_jobs = []
    bg = (lambda fn, *args: io_jobs.append(io_pool.submit(fn, *args))) if BACKGROUND_IO else (lambda fn, *args: fn(*args))
    fut_img = io_pool.submit(read_image_prepared, files[0], P_.work_size, P_.bg_k, P_.pre_blur) if files else None

    for k, f in enumerate(files, 1):
        while sum(not j_.done() for j_ in io_jobs) > MAX_PENDING_WRITES:
            next(j_ for j_ in io_jobs if not j_.done()).result()
        io_jobs[:] = [j_ for j_ in io_jobs if not j_.done()]

        sw = _Stopwatch()
        npx = nreg = ninp = 0
        H_ = W_ = 0
        status = "ok"
        msg = f"[{k}/{len(files)}] {f.name}"
        try:
            cur_img = fut_img
            if k < len(files):
                fut_img = io_pool.submit(read_image_prepared, files[k], P_.work_size, P_.bg_k, P_.pre_blur)
            loaded = cur_img.result()
            sw.lap("read")
            if loaded is None:
                status = "unreadable"
                msg += ": unreadable, skipped"
            else:
                color, g, is_gray, g_work, gb_p = loaded
                H_, W_ = color.shape[:2]
                m, dbg = segment(g, params, return_debug=True, g_work=g_work, gb_p=gb_p)
                npx = int(cv2.countNonZero(m))
                nreg = dbg.get("nreg", 0)
                sw.lap("segmentation")

                if P_.save_masks:
                    bg(write_image, outd / "masks" / f"{f.stem}_mask.png", m * 255, ".png")
                    bg(write_image, outd / "masks" / f"{f.stem}_confidence.png", dbg["conf_map"], ".png")
                if P_.save_highlights:
                    bg(lambda pth, c, mm, ext: write_image(pth, highlight(c, mm), ext), outd / "highlights" / f"highlight_{f.stem}{a.highlight_ext}", color, m, a.highlight_ext)
                if a.save_debug:
                    bg(lambda pth, c, mm, d_: write_image(pth, debug_image(c, mm, d_), ".jpg"), outd / "debug" / f"{f.stem}_debug.jpg", color, m, dbg)
                all_regions += region_rows(f.name, dbg["regions"])
                if P_.save_dark_pixels:
                    all_cands += write_candidates(outd, f.stem, color, dbg)
                pk = [r["peak_darkness"] for r in dbg["regions"]]
                cf = [r["confidence_pct"] for r in dbg["regions"]]
                sw.lap("saving")
                msg += f": {nreg} region(s), {npx} px" + (f", confidence {min(cf):.0f}-{max(cf):.0f} %" if cf else "")

                if do_inpaint:
                    if npx > 0:
                        clean, hole = inpaint_from_segmentation(color, m, dbg, params, gray=g, is_gray=is_gray, keep_gray=True)
                    else:
                        clean, hole = color, np.zeros((H_, W_), bool)
                    sw.lap("inpaint")
                    ninp = int(cv2.countNonZero(hole.view(np.uint8)))
                    to_bgr = is_gray and color.ndim == 3 and clean.ndim == 2
                    bg(lambda pth, img_, ext, conv: write_image(pth, cv2.cvtColor(img_, cv2.COLOR_GRAY2BGR) if conv else img_, ext),
                       outd / "inpainted" / f"{f.stem}_inpainted{a.inpaint_ext}", clean, a.inpaint_ext, to_bgr)
                    if P_.save_inpaint_area:
                        bg(write_image, outd / "inpainted" / f"{f.stem}_inpaint_area.png", hole.astype(np.uint8) * 255, ".png")
                    sw.lap("inpaint_save")
                    msg += f", inpainted {ninp} px"

                rows.append([f.name, nreg, npx, "lens" if dbg["lens_mode"] else "no-lens",
                             round(min(cf), 1) if cf else "", round(max(cf), 1) if cf else "",
                             round(min(pk), 1) if pk else "", round(max(pk), 1) if pk else ""])
        except Exception as e:
            status = f"FAILED: {e}"
            msg += f": FAILED ({e})"
        finally:
            sw.lap("other")
            ph = {n: round(sw.d.get(n, 0.0), 3) for n in PHASES}
            total = round(sw.total(), 3)
            other = round(total - sum(ph.values()), 3)
            timing.append([f.name, W_, H_, nreg, npx, ninp, ph["read"], ph["segmentation"], ph["saving"], ph["inpaint"],
                           ph["inpaint_save"], other, total,
                           round(1000.0 * total / npx, 4) if npx else "",
                           round(1e6 * ph["inpaint"] / ninp, 3) if ninp and ph["inpaint"] > 0 else "", status])
            if status == "ok" or status == "unreadable":
                msg += f" | {total:.1f} s (segmentation {ph['segmentation']:.1f}, inpaint {ph['inpaint']:.1f})"
                msg += f" = {1000.0 * total / npx:.3f} ms per mask pixel" if npx else ""
            print(msg)

    if P_.save_masks:
        with open(outd / "masks" / "confidence.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(REGION_COLS); w.writerows(all_regions)
    if P_.save_dark_pixels:
        with open(outd / "dark_pixels" / "candidates.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(CAND_COLS); w.writerows(all_cands)
    time_of = {r[0]: r[12] for r in timing}
    if P_.save_summary:
        with open(outd / "summary.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "regions", "mask_pixels", "mode", "conf_min_pct", "conf_max_pct", "peak_min", "peak_max", "total_time_s"])
            w.writerows([r + [time_of.get(r[0], "")] for r in rows])
    for job in io_jobs:
        try:
            job.result()
        except Exception as e_:
            print("WARNING: a result file could not be written:", e_)
    io_pool.shutdown()
    if _WORK_POOL is not None:
        _WORK_POOL.shutdown(wait=False)
    batch_s = time.perf_counter() - t_batch
    if P_.save_timing:
        with open(outd / "timing.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(TIME_COLS)
            w.writerows(timing)
            tot_px = sum(r[4] for r in timing)
            ssum = lambda c: round(sum(r[c] for r in timing), 3)
            w.writerow(["TOTAL (all images)", "", "", sum(r[3] for r in timing), tot_px, sum(r[5] for r in timing),
                        ssum(6), ssum(7), ssum(8), ssum(9), ssum(10), ssum(11), ssum(12),
                        round(1000.0 * ssum(12) / tot_px, 4) if tot_px else "", "", ""])
    cmin = [r[4] for r in rows if r[4] != ""]; cmax = [r[5] for r in rows if r[5] != ""]
    if cmin:
        print(f"\nConfidence over all segmented regions: lowest {min(cmin)} %, highest {max(cmax)} %")
    if PROFILE_STAGES and _seg_run._SEG_PROF_N:
        print("Avg seg ms: " + " ".join(f"{k}={v / _seg_run._SEG_PROF_N:.0f}" for k, v in _SEG_PROF_SUM.items()))
    if PROFILE_STAGES and _inp_engine._INP_PROF_N:
        print("Avg inp ms: " + " ".join(f"{k}={v / _inp_engine._INP_PROF_N:.0f}" for k, v in _INP_PROF_SUM.items()))
    print(f"\nAll {len(files)} image(s) processed in {batch_s:.1f} s ({batch_s / max(len(files), 1):.1f} s per image on average)")
    print(f"Done. Results in: {outd.resolve()}")


if __name__ == "__main__":
    main()
