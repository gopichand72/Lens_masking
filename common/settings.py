"""USER SETTINGS - edit the values below (True / False). No command line needed.
Shared runtime objects (_CPU_COUNT, _WORK_POOL) are created here, once."""
import os
from concurrent.futures import ThreadPoolExecutor

IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# ======================================================================================
#  USER SETTINGS  -  edit the values here (True / False). No command line needed.
# ======================================================================================
INPUT_PATH         = r"C:\Users\EmageVision\Downloads\ST48_WorkonContamination\ST48_WorkonContamination\lens"
OUTPUT_PATH        = "./results_v23"
RECURSIVE          = False
USE_GPU            = True    # True = GPU chord morphology + GPU RANSAC + GPU smooth/polar blur (PyTorch CUDA)
INPAINT_THREADS    = 4       # sweet spot for CPU threads (avoids cache/GIL thrashing)
BACKGROUND_IO      = True    # overlap disk reads/writes + gray/resize prep with compute (strictly 1 image at a time)
MAX_PENDING_WRITES = 8       # cap queued background writes to limit RAM use
PROFILE_STAGES     = True    # True = print average ms per stage at the end of the batch

TEXT_OVERLAP       = True    # True = keep current behavior; False = exclude smear areas overlapping text region / text lines
BG_DOWN            = 2       # 2 = 2x max-pool bg_k closing (much faster bg, ~98-99% IoU); 1 = exact 1:1 bg_k closing

RUN_INPAINT        = True
SAVE_MASKS         = False
SAVE_HIGHLIGHTS    = False
SAVE_DARK_PIXELS   = False
SAVE_INPAINT_AREA  = False
SAVE_DEBUG         = False
SAVE_SUMMARY       = True
SAVE_TIMING        = True

HIGHLIGHT_EXT      = ".bmp"
INPAINT_EXT        = ".bmp"
# ======================================================================================

_CPU_COUNT = os.cpu_count() or 8
_WORK_POOL = ThreadPoolExecutor(max_workers=max(4, INPAINT_THREADS)) if INPAINT_THREADS > 1 else None
