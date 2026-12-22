"""Inpainting package: fills segmented defects (smooth / polar / halo)."""
from inpainting.pipeline import inpaint_from_segmentation
from inpainting.crops import inpaint_neat
from inpainting.warmup import warmup_inpainting_kernels

__all__ = ["inpaint_from_segmentation", "inpaint_neat", "warmup_inpainting_kernels"]
