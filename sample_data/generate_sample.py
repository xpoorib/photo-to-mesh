"""Generate a synthetic photogrammetry sample dataset.

Renders a procedurally-textured *cube* from many orbiting viewpoints using a
tiny dependency-free software rasteriser with **per-pixel** texturing.  A cube
is ideal for demonstrating classical SfM: it is convex (so the OpenCV
fallback's convex-hull meshing reproduces it exactly) and each face carries a
dense, high-contrast, per-face-tinted checkerboard that gives SIFT/ORB plenty
of repeatable corners across views.

Run
---
    python -m sample_data.generate_sample --out sample_data/images --views 12
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import List, Tuple

import numpy as np


# --------------------------------------------------------------------------
# Geometry: a cube with 24 vertices (4 per face).  Each vertex stores the local
# UV of its face corner so the rasteriser can interpolate UVs per pixel and
# evaluate the procedural texture per fragment.
# --------------------------------------------------------------------------
def textured_cube(half: float = 1.5):
    faces_def = [
        ((half, -half, -half), (0, 0, 1), (0, 1, 0), (1, 0, 0)),
        ((-half, -half, half), (0, 0, -1), (0, 1, 0), (-1, 0, 0)),
        ((-half, half, -half), (1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((-half, -half, half), (1, 0, 0), (0, 0, -1), (0, -1, 0)),
        ((-half, -half, half), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((half, -half, -half), (-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    ]
    verts: List[List[float]] = []
    vuv: List[List[float]] = []
    vface: List[int] = []
    face_normals: List[List[float]] = []
    fn_faces: List[int] = []
    corner_uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for fi, (origin, u, v, normal) in enumerate(faces_def):
        u = np.array(u, dtype=float)
        v = np.array(v, dtype=float)
        # Consistent winding: require u x v to oppose the outward normal so
        # every face has the same screen-space orientation (otherwise
        # back-face culling keeps some faces only when seen from inside).
        if float(np.dot(np.cross(u, v), normal)) > 0:
            u, v = v, u
        for (su, sv) in corner_uv:
            p = np.array(origin) + su * 2 * half * u + sv * 2 * half * v
            verts.append(p.tolist())
            vuv.append([su, sv])
            vface.append(fi)
            face_normals.append(normal)
    base = 0
    faces: List[List[int]] = []
    for _ in range(6):
        a, b, c, d = base, base + 1, base + 2, base + 3
        faces.append([a, b, c]); faces.append([a, c, d])
        fn_faces.extend([vface[base]] * 2)
        base += 4
    return (np.array(verts, dtype=np.float64),
            np.array(faces, dtype=np.int64),
            np.array(vuv, dtype=np.float64),
            np.array(vface, dtype=np.int64),
            np.array(face_normals, dtype=np.float64),
            np.array(fn_faces, dtype=np.int64))


def _cell_hash(face_idx: int, cu: int, cv: int) -> float:
    """Deterministic pseudo-random value in [0, 1) per (face, cell)."""
    h = (face_idx * 73856093) ^ (cu * 19349663) ^ (cv * 83492791)
    h = (h * 2654435761) & 0xFFFFFFFF
    return (h % 1000) / 1000.0


def _marker_hit(marker: int, du: float, dv: float, s: float) -> bool:
    """Shape test for the face-centre marker at scale ``s``."""
    r = math.hypot(du, dv)
    if marker == 0:      # ring + centre dot
        return (0.10 * s < r < 0.14 * s) or (r < 0.045 * s)
    if marker == 1:      # solid disc
        return r < 0.10 * s
    if marker == 2:      # plus sign
        return ((abs(du) < 0.035 * s and abs(dv) < 0.13 * s) or
                (abs(dv) < 0.035 * s and abs(du) < 0.13 * s))
    if marker == 3:      # hollow square
        m = max(abs(du), abs(dv))
        return 0.07 * s < m < 0.11 * s
    if marker == 4:      # diagonal cross (X)
        return abs(abs(du) - abs(dv)) < 0.03 * s and r < 0.15 * s
    return False         # marker 5: none


def _glyph_hit(shape: int, a: float, b: float) -> bool:
    """Shape test for a per-cell glyph in normalised cell coordinates."""
    if shape == 0:       # square
        return max(abs(a), abs(b)) < 0.5
    if shape == 1:       # circle
        return a * a + b * b < 0.25
    if shape == 2:       # horizontal bar
        return abs(b) < 0.18 and abs(a) < 0.5
    if shape == 3:       # vertical bar
        return abs(a) < 0.18 and abs(b) < 0.5
    if shape == 4:       # diagonal bar
        return abs(a - b) < 0.22 and max(abs(a), abs(b)) < 0.5
    return abs(a) + abs(b) < 0.55          # 5: diamond


def face_color(face_idx: int, u: float, v: float) -> np.ndarray:
    """Dense, structurally-unique texture.

    Every face gets a qualitatively different design — checker vs. stripes,
    a unique glyph shape, and a unique centre marker — because SIFT is
    contrast-normalised and scale-invariant: tinting or rescaling the same
    pattern per face does not stop cross-face matches (ring-to-ring across
    two different faces poisoned the ratio test).  Fully deterministic.
    """
    palettes = [
        np.array([0.95, 0.20, 0.20]), np.array([0.20, 0.45, 0.95]),
        np.array([0.20, 0.85, 0.30]), np.array([0.95, 0.85, 0.20]),
        np.array([0.75, 0.25, 0.95]), np.array([0.15, 0.90, 0.90]),
    ]
    base = palettes[face_idx % 6]
    # A different grid density per face as well (SIFT scale invariance
    # largely cancels this, but it costs nothing).
    cells = 9 + 2 * face_idx          # 9, 11, 13, 15, 17, 19
    cu, cv = int(u * cells), int(v * cells)
    jitter = 0.75 + 0.5 * _cell_hash(face_idx, cu, cv)

    # Base pattern alternates checker / stripes so adjacent cube faces are
    # structurally disjoint (opposite faces never share a view).
    pattern = face_idx % 6
    if pattern in (0, 2, 4):
        checker = (cu + cv) % 2
        intensity = 0.22 + 0.68 * checker
    elif pattern == 1:                # vertical stripes
        intensity = (0.22, 0.55, 0.90)[cu % 3]
    elif pattern == 3:                # horizontal stripes
        intensity = (0.22, 0.55, 0.90)[cv % 3]
    else:                             # diagonal stripes (face 5)
        intensity = (0.22, 0.55, 0.90)[(cu + cv) % 3]
    col = base * (intensity * jitter)

    # Per-cell structural glyph — shape depends on the face so the same
    # cell on two different faces can never look alike.
    fu = (u * cells) - cu
    fv = (v * cells) - cv
    h1 = _cell_hash(face_idx + 101, cu, cv)
    h2 = _cell_hash(face_idx + 207, cu, cv)
    h3 = _cell_hash(face_idx + 313, cu, cv)
    gx, gy = 0.15 + 0.5 * h1, 0.15 + 0.5 * h2
    gs = 0.16 + 0.14 * h3
    a = (fu - gx) / gs
    b = (fv - gy) / gs
    if _glyph_hit(pattern, a, b):
        # High contrast against the cell: white on dark cells, black on
        # bright ones (the original colouring left dark-cell glyphs nearly
        # invisible in grayscale).
        col = (np.array([0.02, 0.02, 0.02]) if intensity > 0.5
               else np.array([1.0, 1.0, 1.0]))

    # Unique centre marker per face: white shape + black outline so it
    # stays visible on any background.  Marker 5 is deliberately absent.
    du, dv = u - 0.5, v - 0.5
    if _marker_hit(pattern, du, dv, 1.0):
        col = np.array([1.0, 1.0, 1.0])
    elif _marker_hit(pattern, du, dv, 1.18):
        col = np.array([0.02, 0.02, 0.02])
    return np.clip(col, 0, 1)


def _barycentric(p, a, b, c) -> Tuple[float, float, float]:
    denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(denom) < 1e-12:
        return (-1.0, -1.0, -1.0)
    w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / denom
    w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / denom
    w2 = 1.0 - w0 - w1
    return w0, w1, w2


def render_object(verts, faces, vuv, vface, face_normals, fn_faces,
                  cam_pos, look_at, up, width, height,
                  fov=math.radians(45)) -> np.ndarray:
    f = look_at - cam_pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    # Right-handed camera basis (rows r,u,f must have det=+1): with the
    # opposite order the basis is mirrored and back-face culling keeps the
    # cube's interior instead of its exterior.
    u = np.cross(f, r)
    R = np.vstack([r, u, f])
    t = -R @ cam_pos
    # Square-pixel K matching the engine's no-EXIF fallback: f = 1.2 * width.
    fpx = 1.2 * width
    K = np.array([[fpx, 0, width / 2.0],
                  [0, fpx, height / 2.0],
                  [0, 0, 1.0]])
    img = np.zeros((height, width, 3), dtype=np.float32)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    light = np.array([0.4, 0.8, 0.5])
    light = light / np.linalg.norm(light)

    v_cam = (R @ verts.T + t.reshape(3, 1)).T
    v_screen = (K @ (v_cam / v_cam[:, 2:3]).T).T

    for fidx in range(faces.shape[0]):
        ia, ib, ic = faces[fidx]
        a, b, c = v_screen[ia], v_screen[ib], v_screen[ic]
        if a[2] <= 0 or b[2] <= 0 or c[2] <= 0:
            continue
        e1 = b[:2] - a[:2]
        e2 = c[:2] - a[:2]
        if e1[0] * e2[1] - e1[1] * e2[0] <= 0:  # back-face cull
            continue
        fi = int(vface[ia])
        normal = face_normals[fn_faces[fidx]]
        # Mostly-flat shading: strong directional lighting would push
        # back-lit faces below SIFT's contrast threshold.
        diffuse = 0.78 + 0.22 * max(0.0, float(normal @ light))
        ua, va = vuv[ia]; ub, vb = vuv[ib]; uc, vc = vuv[ic]
        # True camera-space depths (v_screen[:,2] is the homogeneous 1).
        z0 = float(v_cam[ia, 2])
        z1 = float(v_cam[ib, 2])
        z2 = float(v_cam[ic, 2])
        if z0 <= 1e-6 or z1 <= 1e-6 or z2 <= 1e-6:
            continue
        x0 = max(0, int(min(a[0], b[0], c[0])))
        x1 = min(width - 1, int(max(a[0], b[0], c[0])))
        y0 = max(0, int(min(a[1], b[1], c[1])))
        y1 = min(height - 1, int(max(a[1], b[1], c[1])))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                w0, w1, w2 = _barycentric(np.array([x, y]), a, b, c)
                if w0 < -1e-3 or w1 < -1e-3 or w2 < -1e-3:
                    continue
                iz = w0 / z0 + w1 / z1 + w2 / z2
                z = 1.0 / iz
                if z < zbuf[y, x]:
                    zbuf[y, x] = z
                    # Perspective-correct UV: divide by vertex depth and
                    # renormalize. Affine interpolation warps the texture
                    # differently per view, which makes even true feature
                    # matches violate the cameras' epipolar geometry.
                    upix = (w0 * ua / z0 + w1 * ub / z1 + w2 * uc / z2) / iz
                    vpix = (w0 * va / z0 + w1 * vb / z1 + w2 * vc / z2) / iz
                    col = face_color(fi, upix, vpix) * diffuse
                    img[y, x] = col
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def generate(out_dir, views=12, width=320, height=240, half=1.5) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    verts, faces, vuv, vface, face_normals, fn_faces = textured_cube(half)

    paths = []
    cam_info = []
    for i in range(views):
        ang = 2 * math.pi * i / views
        cx = 4.5 * math.cos(ang)
        cz = 4.5 * math.sin(ang)
        cy = 1.2
        cam_pos = np.array([cx, cy, cz])
        img = render_object(verts, faces, vuv, vface, face_normals, fn_faces,
                            cam_pos, np.zeros(3), np.array([0.0, 1.0, 0.0]),
                            width, height)
        fname = f"view_{i:02d}.png"
        path = os.path.join(out_dir, fname)
        _save_png(path, img)
        paths.append(path)
        cam_info.append({"file": fname, "position": cam_pos.tolist()})

    meta = {"object": "textured_cube", "views": views, "size": [width, height],
            "half": half, "cameras": cam_info}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return paths


def _save_png(path, img) -> None:
    try:
        from PIL import Image
        Image.fromarray(img, "RGB").save(path)
        return
    except Exception:
        pass
    h, w = img.shape[:2]
    with open(path.replace(".png", ".ppm"), "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(img.astype(np.uint8).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic sample dataset")
    ap.add_argument("--out", default="sample_data/images")
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    args = ap.parse_args()
    paths = generate(args.out, args.views, args.width, args.height)
    print(f"Wrote {len(paths)} synthetic images to {args.out}")


if __name__ == "__main__":
    main()
