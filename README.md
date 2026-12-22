# seg_v23 – split into folders

Same code as `seg_v23.py`, reorganised. Function bodies are copied unchanged.

```
seg_project/
├── main/            main.py (entry point), cli.py (argparse/Params), runtime.py (gpu_init = numba warm-up + GPU self-test)
├── segmentation/    segmenter.py (segment), circle_fit, ring_pattern, text_detection, tears, watershed_grow,
│                    regions, box_ops, gpu_ops, numba_kernels, outputs (highlight/debug/CSV rows), warmup
├── inpainting/      pipeline.py (inpaint_from_segmentation), crops, engine, planning, polar, polar_fill, rim,
│                    halo, clone, fill, geometry, numba_kernels, warmup
└── common/          code used by BOTH sides: settings.py (USER SETTINGS), params.py, gpu_backend.py,
                     morphology.py, cv_utils.py, image_io.py, stopwatch.py, numba_support.py
```

## Run
    python main/main.py                      # uses the USER SETTINGS in common/settings.py
    python main/main.py -i <folder> -o <out> --no-gpu ...   # same command-line options as before

## Configuration

Before running the program, update the two main source locations:

1. Open [`common/settings.py`](common/settings.py) and set:
   - `INPUT_PATH` to the folder containing the lens images
   - `OUTPUT_PATH` to the folder where results should be written
   - `RECURSIVE`, `USE_GPU`, save options, and other runtime settings as needed

2. Open [`common/params.py`](common/params.py) and edit the values in the `Params` dataclass. These values control segmentation thresholds, lens and defect filtering, text/tear handling, and inpainting behavior.

For example:

```python
# common/settings.py
INPUT_PATH  = r"D:\lens\input_images"
OUTPUT_PATH = r"D:\lens\segmentation_results"

# common/params.py
work_size: int = P(2048, "working resolution")
detect_floor: float = P(22.0, "tight decision mask floor")
inpaint_halo_iters: int = P(2, "halo growth iterations")
```

On Windows, use a raw string (`r"..."`) for paths or escape backslashes (for example, `"D:\\lens\\input_images"`).

## Where things are
* Input/output paths and runtime flags (`INPUT_PATH`, `OUTPUT_PATH`, `USE_GPU`, `SAVE_*`) -> `common/settings.py`
* Tunable segmentation and inpainting parameters (`Params` dataclass) -> `common/params.py`
* GPU globals (_GPU_ON, _GXP, _TORCH ...) live only in `common/gpu_backend.py`; other modules read them as `_gb._GPU_ON` etc.

## Guides

| Document | Purpose |
|---|---|
| [`lens_manual.pdf`](guide/lens_manual.pdf) | User guide for workflows, inputs, outputs, and runtime behavior. |
| [`lens_parameters_visual_guide.pdf`](guide/lens_parameters_visual_guide.pdf) | Visual examples showing how segmentation and inpainting settings affect lens images. |
| [`seg_v24_gpu.py Complete Knowledge Transfer & Engineering Manual.pdf`](guide/seg_v24_gpu.py%20Complete%20Knowledge%20Transfer%20%26%20Engineering%20Manual.pdf) | Engineering reference for architecture, GPU behavior, debugging, and maintenance. |

To regenerate the visual parameter guide, run [`guide/generate_param_pdf.py`](guide/generate_param_pdf.py).
