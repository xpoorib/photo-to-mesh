"""Surface reconstruction and mesh cleanup.

Turns a point cloud (from a reconstruction engine) into an editable mesh and
offers AI-free cleanup operations.  Geometry only — no generative AI.
"""
from .mesh import (
    build_mesh_from_points,
    billboard_from_image,
    cleanup_mesh,
    repair_mesh,
    decimate_vertex_cluster,
    remove_outlier_components,
    fill_holes,
    smooth_mesh,
)

__all__ = [
    "build_mesh_from_points",
    "billboard_from_image",
    "cleanup_mesh",
    "repair_mesh",
    "decimate_vertex_cluster",
    "remove_outlier_components",
    "fill_holes",
    "smooth_mesh",
]
