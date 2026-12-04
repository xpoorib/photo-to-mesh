"""Local, AI-free cleanup tools.

Everything here runs on the CPU with OpenCV / trimesh — no models, no network.
Includes image background removal (GrabCut) and mesh cleanup operations
(outlier removal, hole filling, decimation, smoothing, repair).
"""
from .cleanup import (
    segment_foreground,
    remove_background_images,
    remove_outliers,
    fill_holes,
    decimate,
    smooth,
    repair,
    cleanup_mesh as cleanup_all,
)

__all__ = [
    "segment_foreground",
    "remove_background_images",
    "remove_outliers",
    "fill_holes",
    "decimate",
    "smooth",
    "repair",
    "cleanup_all",
]
