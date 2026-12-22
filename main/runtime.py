"""Runtime initialisation: numba warm-up (both sides) + GPU backend self-test.
Same order as the original gpu_init(): warm-up first, then backend detection / self-test."""
from common.gpu_backend import gpu_init_backend
from inpainting.warmup import warmup_inpainting_kernels
from segmentation.warmup import warmup_segmentation_kernels


def gpu_init(use_gpu=True, verbose=True):
    # Warm up Numba JIT functions once before batch timing starts
    warmup_inpainting_kernels()
    warmup_segmentation_kernels()
    return gpu_init_backend(use_gpu, verbose)
