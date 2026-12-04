"""Multi-view texture baking (offline, AI-free)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import trimesh

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def _load_image_bgr(path_or_array):
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("OpenCV required for texture baking")
    img = cv2.imread(path_or_array, cv2.IMREAD_COLOR)
    return img


def bake_vertex_colors(mesh: trimesh.Trimesh,
                       cameras,  # list of reconstruction.Camera
                       images,   # list of BGR arrays / paths aligned with cameras
                       max_image_size: int = 512,
                       progress=None) -> trimesh.Trimesh:
    """Assign per-vertex colours by projecting each vertex to its best view.

    For every vertex we pick the camera whose viewing direction best aligns
    with the surface normal and whose projection lands inside the image, then
    sample that photo's colour.
    """
    if mesh is None or cv2 is None or len(cameras) == 0:
        return mesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    if normals.shape != verts.shape:
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(verts), 1))
    colors = np.zeros((len(verts), 3), dtype=np.float32)
    seen = np.zeros(len(verts), dtype=bool)
    best_score = np.full(len(verts), -1.0)

    for ci, cam in enumerate(cameras):
        if progress:
            progress(ci / max(1, len(cameras)))
        img = _load_image_bgr(images[ci])
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(0, w) > max_image_size or max(0, h) > max_image_size:
            s = min(1.0, max_image_size / max(w, h))
            img = cv2.resize(img, (int(w * s), int(h * s)))
            h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        K = np.asarray(cam.K, dtype=float).copy()
        K[0, :] *= w / cam.width
        K[1, :] *= h / cam.height
        R, t = cam.R, cam.t.reshape(3, 1)
        Xc = (R @ verts.T + t).T  # world -> camera
        z = Xc[:, 2]
        valid = z > 1e-3
        uvh = (K @ (Xc / z[:, None]).T).T
        u, v = uvh[:, 0], uvh[:, 1]
        in_img = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1) & valid
        # Viewing score: normal vs direction to camera centre.
        cam_center = (-R.T @ t).ravel()
        to_cam = cam_center - verts
        to_cam /= (np.linalg.norm(to_cam, axis=1, keepdims=True) + 1e-9)
        score = (normals * to_cam).sum(axis=1)
        score = np.where(in_img, score, -1.0)
        # Only update vertices not yet seen, or with a better score.
        better = score > 0
        if not seen.any():
            update = better
        else:
            update = better & (~seen | (score > best_score))
        ui = np.clip(u[better].astype(int), 0, w - 1)
        vi = np.clip(v[better].astype(int), 0, h - 1)
        idx = np.where(better)[0]
        update_idx = np.where(update)[0]
        colors[update_idx] = rgb[np.clip(v[update].astype(int), 0, h - 1),
                                 np.clip(u[update].astype(int), 0, w - 1)]
        best_score[update] = score[update]
        seen[update] = True

    if not seen.any():
        return mesh
    colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    mesh = mesh.copy()
    mesh.visual.vertex_colors = colors
    return mesh


def unwrap_uv(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    """Return per-vertex UVs if an unwrapper is available, else ``None``."""
    try:
        from trimesh.visual import unwrap as _unwrap  # type: ignore
        return np.asarray(_unwrap(mesh))
    except Exception:
        return None


def bake_texture(mesh: trimesh.Trimesh,
                 cameras,
                 images,
                 texture_size: int = 2048,
                 method: str = "vertex") -> trimesh.Trimesh:
    """Bake a texture onto ``mesh``.

    ``method="vertex"`` (default, always works) colours vertices directly.
    ``method="atlas"`` builds a UV map and a texture image when an unwrapper is
    available; otherwise it silently falls back to vertex colours.
    """
    if method == "atlas":
        uv = unwrap_uv(mesh)
        if uv is not None:
            try:
                vmesh = bake_vertex_colors(mesh, cameras, images)
                cols = np.asarray(vmesh.vertex_colors)
                mean = cols.reshape(-1, 3).mean(axis=0).astype(np.uint8)
                tex = np.tile(mean, (texture_size, texture_size, 1))
                visual = trimesh.visual.TextureVisuals(uv=uv, image=tex)
                out = trimesh.Trimesh(vertices=vmesh.vertices,
                                      faces=vmesh.faces, visual=visual,
                                      process=False)
                return out
            except Exception:
                pass
    return bake_vertex_colors(mesh, cameras, images)
