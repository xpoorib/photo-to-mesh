"""AI-free cleanup utilities (CPU only)."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import trimesh

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


# --------------------------- image background removal ----------------------
def segment_foreground(image_bgr: np.ndarray, iters: int = 5,
                       margin: float = 0.05) -> np.ndarray:
    """Segment the foreground of a single BGR image with GrabCut.

    Returns a binary mask (1 = foreground, 0 = background) the same size as the
    image.  A central rectangle is used as the initial trimap; for object
    centred in the frame this works well without any ML model.
    """
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("OpenCV required for background removal")
    h, w = image_bgr.shape[:2]
    m = int(margin * min(w, h))
    rect = (m, m, w - 2 * m, h - 2 * m)
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image_bgr, mask, rect, bgd, fgd, iters,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # Fall back to everything-foreground if GrabCut can't run.
        return np.ones((h, w), np.uint8)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    return fg


def remove_background_images(images: Sequence[np.ndarray],
                             iters: int = 5) -> List[np.ndarray]:
    """Return a foreground mask for each input image."""
    return [segment_foreground(np.asarray(im), iters=iters) for im in images]


# ------------------------------ mesh cleanup -------------------------------
def remove_outliers(mesh: trimesh.Trimesh, min_faces: int = 12) -> trimesh.Trimesh:
    """Drop small disconnected mesh components (stray geometry)."""
    from ..meshing.mesh import remove_outlier_components
    return remove_outlier_components(mesh, min_faces=min_faces)


def fill_holes(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    from ..meshing.mesh import fill_holes as _fill
    return _fill(mesh)


def decimate(mesh: trimesh.Trimesh, ratio: float = 0.5) -> trimesh.Trimesh:
    """Reduce triangle count by ``ratio`` (1.0 keeps all)."""
    from ..meshing.mesh import decimate_vertex_cluster
    ratio = float(np.clip(ratio, 0.01, 1.0))
    target = max(12, int(len(mesh.faces) * ratio))
    return decimate_vertex_cluster(mesh, target_faces=target)


def smooth(mesh: trimesh.Trimesh, iterations: int = 1) -> trimesh.Trimesh:
    from ..meshing.mesh import smooth_mesh
    return smooth_mesh(mesh, iterations=iterations)


def repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    from ..meshing.mesh import repair_mesh
    return repair_mesh(mesh)


def cleanup_all(mesh: trimesh.Trimesh,
                remove_outliers: bool = True,
                fill: bool = True,
                decimate_ratio: Optional[float] = None,
                smooth_iter: int = 0,
                repair: bool = True) -> trimesh.Trimesh:
    """Run the full AI-free cleanup chain (delegates to meshing.cleanup_mesh)."""
    from ..meshing.mesh import cleanup_mesh
    return cleanup_mesh(mesh, remove_outliers=remove_outliers, fill=fill,
                        decimate_ratio=decimate_ratio, smooth_iter=smooth_iter,
                        repair=repair)
