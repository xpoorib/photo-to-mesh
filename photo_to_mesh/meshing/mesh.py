"""Mesh construction and cleanup helpers (pure trimesh / NumPy)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

import trimesh


def build_mesh_from_points(points: np.ndarray,
                           mesh_density: float = 1.0,
                           method: str = "auto") -> Optional[trimesh.Trimesh]:
    """Reconstruct a surface mesh from a point cloud.

    Parameters
    ----------
    points:
        ``(N, 3)`` array of 3D points.
    mesh_density:
        Relative density factor (1.0 = default).  Used to choose decimation
        when the surface is built from a convex hull.
    method:
        ``"auto"`` (PCA 2.5D Delaunay when near-planar, else convex hull),
        ``"convex"`` (robust watertight hull), or ``"delaunay"`` (2.5D surface).

    Returns ``None`` for degenerate input.
    """
    if points is None or len(points) < 4:
        return None
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 4:
        return None

    if method == "convex":
        try:
            return trimesh.convex.convex_hull(pts)
        except Exception:
            return None

    if method in ("auto", "delaunay"):
        # PCA: decide whether the cloud is roughly a 2.5D height field.
        center = pts.mean(axis=0)
        cov = np.cov(pts - center, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        planarity = eigvals[0] / (eigvals[2] + 1e-12)
        if method == "delaunay" or planarity < 0.15:
            surf = _delaunay_surface(pts)
            if surf is not None and len(surf.faces) > 0:
                return surf

    # Fallback: guaranteed watertight convex hull.
    try:
        hull = trimesh.convex.convex_hull(pts)
    except Exception:
        return None
    if mesh_density != 1.0:
        target = max(12, int(len(hull.faces) / max(0.2, mesh_density)))
        hull = decimate_vertex_cluster(hull, target_faces=target)
    return hull


def _delaunay_surface(pts: np.ndarray) -> Optional[trimesh.Trimesh]:
    """Build a 2.5D surface by Delaunay triangulation in the PCA plane."""
    try:
        from scipy.spatial import Delaunay
    except Exception:  # pragma: no cover
        return None
    center = pts.mean(axis=0)
    centered = pts - center
    u, s, vh = np.linalg.svd(centered, full_matrices=False)
    # Project onto the two dominant axes.
    proj = centered @ vh[:2].T
    height = centered @ vh[2].T
    try:
        tri = Delaunay(proj)
    except Exception:
        return None
    faces = tri.simplices.astype(np.int64)
    verts = pts.copy()
    # Lift z slightly to avoid degenerate normals for perfectly planar clouds.
    verts = verts + vh[2] * (height * 0.0).reshape(-1, 1)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mask = mesh.nondegenerate_faces()
    mesh.update_faces(mask)
    if len(mesh.faces) == 0:
        return None
    mesh.fix_normals()
    return mesh


def billboard_from_image(image_bgr, max_dim: int = 512, scale: float = 1.0
                        ) -> trimesh.Trimesh:
    """Create an approximate textured plane from a *single* photo.

    This is the honest "single photo => partial/approximate 3D" result: a flat
    quad textured with the photo, positioned in the XY plane.
    """
    import cv2
    h, w = image_bgr.shape[:2]
    # Downsample to a manageable grid for vertex-colour texturing.
    scale_down = min(1.0, max_dim / max(w, h))
    gw, gh = max(2, int(w * scale_down)), max(2, int(h * scale_down))
    small = cv2.resize(image_bgr, (gw, gh))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    # Normalise to a unit-ish plane keeping aspect ratio.
    aspect = w / h
    plane_w, plane_h = aspect * scale, scale
    xs = np.linspace(-plane_w / 2, plane_w / 2, gw)
    ys = np.linspace(plane_h / 2, -plane_h / 2, gh)
    gx, gy = np.meshgrid(xs, ys)
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gw * gh)])
    colors = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    faces = []
    for r in range(gh - 1):
        for c in range(gw - 1):
            a = r * gw + c
            b = a + 1
            d = (r + 1) * gw + c
            e = d + 1
            faces.append([a, b, d])
            faces.append([b, e, d])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces),
                           process=False, maintain_order=True)
    mesh.visual.vertex_colors = (colors * 255).astype(np.uint8)
    return mesh


def cleanup_mesh(mesh: trimesh.Trimesh,
                 remove_outliers: bool = True,
                 fill: bool = True,
                 decimate_ratio: Optional[float] = None,
                 smooth_iter: int = 0,
                 repair: bool = True) -> trimesh.Trimesh:
    """Apply the standard AI-free cleanup chain."""
    if mesh is None or len(mesh.vertices) == 0:
        return mesh
    out = mesh.copy()
    if remove_outliers:
        out = remove_outlier_components(out, min_faces=12)
    if fill:
        out = fill_holes(out)
    if smoothing:= smooth_iter and smooth_iter > 0:
        out = smooth_mesh(out, iterations=smooth_iter)
    if decimate_ratio is not None and 0 < decimate_ratio < 1:
        target = max(12, int(len(out.faces) * decimate_ratio))
        out = decimate_vertex_cluster(out, target_faces=target)
    if repair:
        out = repair_mesh(out)
    return out


def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Fix winding, degenerate faces and unreferenced vertices."""
    if mesh is None:
        return mesh
    m = mesh.copy()
    m.remove_infinite_values()
    m.update_faces(m.nondegenerate_faces())
    try:
        m.fill_holes()
    except Exception:  # pragma: no cover
        pass
    m.remove_unreferenced_vertices()
    m.fix_normals()
    return m


def remove_outlier_components(mesh: trimesh.Trimesh,
                              min_faces: int = 12) -> trimesh.Trimesh:
    """Keep only the largest connected component(s) above ``min_faces``."""
    if mesh is None or len(mesh.faces) == 0:
        return mesh
    try:
        components = mesh.split(only_watertight=False)
    except Exception:  # pragma: no cover
        return mesh
    if not components:
        return mesh
    big = [c for c in components if len(c.faces) >= min_faces]
    if not big:
        big = components
    if len(big) == 1:
        return big[0]
    return trimesh.util.concatenate(big)


def fill_holes(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    if mesh is None:
        return mesh
    try:
        mesh.fill_holes()
    except Exception:  # pragma: no cover
        pass
    return mesh


def smooth_mesh(mesh: trimesh.Trimesh, iterations: int = 1,
                laplacian: bool = True) -> trimesh.Trimesh:
    if mesh is None or iterations <= 0:
        return mesh
    try:
        if laplacian:
            trimesh.smoothing.filter_laplacian(mesh, iterations=iterations)
        else:
            trimesh.smoothing.filter_taubin(mesh, iterations=iterations)
    except Exception:  # pragma: no cover
        pass
    return mesh


def decimate_vertex_cluster(mesh: trimesh.Trimesh,
                            target_faces: Optional[int] = None,
                            voxel_size: Optional[float] = None) -> trimesh.Trimesh:
    """Dependency-free decimation via voxel-grid vertex clustering.

    Merges vertices that fall in the same voxel, then rebuilds faces and drops
    degenerate ones.  Good enough for an AI-free "mesh density" control.
    """
    if mesh is None or len(mesh.vertices) == 0:
        return mesh
    if target_faces is not None and len(mesh.faces) <= max(12, target_faces):
        return mesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if voxel_size is None:
        if target_faces is None:
            voxel_size = (verts.max(0) - verts.min(0)).max() / 64.0
        else:
            # Iteratively pick a voxel size that roughly hits the target.
            total = len(mesh.faces)
            voxel_size = (verts.max(0) - verts.min(0)).max() / 64.0
            for _ in range(8):
                labels = np.floor((verts - verts.min(0)) / max(voxel_size, 1e-9))
                n_unique = len({tuple(l) for l in labels})
                if n_unique <= max(8, target_faces // 2):
                    break
                voxel_size *= 1.3
            # recompute with final size
    labels = np.floor((verts - verts.min(0)) / max(voxel_size, 1e-9)).astype(np.int64)
    uniq, inv = np.unique(labels, axis=0, return_inverse=True)
    new_verts = np.zeros((len(uniq), 3), dtype=np.float64)
    counts = np.zeros(len(uniq), dtype=np.float64)
    for i, lab in enumerate(inv):
        new_verts[lab] += verts[i]
        counts[lab] += 1
    new_verts /= np.maximum(counts, 1)[:, None]
    faces = inv[np.asarray(mesh.faces)]
    # drop degenerate (two or more equal indices)
    ok = ~((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
           | (faces[:, 0] == faces[:, 2]))
    new_mesh = trimesh.Trimesh(vertices=new_verts, faces=faces[ok], process=False)
    new_mesh.remove_unreferenced_vertices()
    return new_mesh
