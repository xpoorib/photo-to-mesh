"""COLMAP + OpenMVS backend.

This is the high-quality primary engine.  It shells out to the ``colmap`` and
OpenMVS (``InterfaceCOLMAP``, ``DensifyPointCloud``, ``ReconstructMesh``,
``RefineMesh``, ``TextureMesh``) command-line tools, which must be installed
and on ``PATH``.  When they are present this engine is used automatically;
otherwise the OpenCV fallback engine runs instead.

Nothing in this module is executed unless :meth:`available` returns ``True``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import List, Optional

import numpy as np

from ..logging_utils import CancelledError, ProgressContext
from .engine_base import (
    Camera,
    ReconstructionContext,
    ReconstructionEngine,
    ReconstructionResult,
)


def _which(binary: str) -> Optional[str]:
    return shutil.which(binary)


class ColmapOpenMVSEngine(ReconstructionEngine):
    name = "colmap_openmvs"

    @staticmethod
    def available() -> bool:
        return all(_which(name) is not None for name in (
            "colmap", "InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh",
            "RefineMesh", "TextureMesh"))

    # ------------------------------------------------------------------
    def reconstruct(self, ctx: ReconstructionContext) -> ReconstructionResult:
        ctx.check_cancel()
        bus = ctx.bus
        settings = ctx.settings
        work = os.path.join(ctx.workdir, "colmap")
        os.makedirs(work, exist_ok=True)
        image_dir = os.path.join(work, "images")
        os.makedirs(image_dir, exist_ok=True)

        # Symlink (or copy) input images for COLMAP to read.
        paths = ctx.image_set.paths
        for i, p in enumerate(paths):
            dst = os.path.join(image_dir, f"{i:06d}{os.path.splitext(p)[1]}")
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            try:
                os.symlink(os.path.abspath(p), dst)
            except OSError:
                shutil.copyfile(p, dst)

        db_path = os.path.join(work, "database.db")
        sparse_dir = os.path.join(work, "sparse")
        dense_dir = os.path.join(work, "dense")
        os.makedirs(sparse_dir, exist_ok=True)
        os.makedirs(dense_dir, exist_ok=True)

        gpu_flag = "--SiftExtraction.use_gpu" if settings.use_gpu else ""
        use_gpu = "1" if settings.use_gpu else "0"

        # 1. feature extraction
        self._run([
            "colmap", "feature_extractor",
            "--database_path", db_path,
            "--image_path", image_dir,
            "--SiftExtraction.max_image_size", str(settings.max_image_size),
            "--SiftExtraction.max_num_features", str(settings.num_features),
            "--SiftExtraction.use_gpu", use_gpu,
        ], ctx, "feature_extraction", 0.0, 0.2)

        # 2. matching
        self._run([
            "colmap", "exhaustive_matcher",
            "--database_path", db_path,
            "--SiftMatching.use_gpu", use_gpu,
        ], ctx, "image_matching", 0.2, 0.4)

        # 3. sparse mapper
        self._run([
            "colmap", "mapper",
            "--database_path", db_path,
            "--image_path", image_dir,
            "--output_path", sparse_dir,
        ], ctx, "sparse_reconstruction", 0.4, 0.6)

        # COLMAP mapper writes each model into a numbered subdirectory.
        models = sorted(os.path.join(sparse_dir, name) for name in os.listdir(sparse_dir)
                        if os.path.isdir(os.path.join(sparse_dir, name)))
        if not models:
            raise RuntimeError("COLMAP mapper did not produce a sparse model")
        sparse_model = models[0]
        # Convert sparse model to TXT so we can read cameras/poses.
        txt_dir = os.path.join(work, "sparse_txt")
        os.makedirs(txt_dir, exist_ok=True)
        self._run([
            "colmap", "model_converter",
            "--input_path", sparse_model,
            "--output_path", txt_dir,
            "--output_type", "TXT",
        ], ctx, "sparse_reconstruction", 0.6, 0.62)

        # 4. undistort images for dense/MVS
        self._run([
            "colmap", "image_undistorter",
            "--image_path", image_dir,
            "--input_path", sparse_model,
            "--output_path", dense_dir,
            "--output_type", "COLMAP",
        ], ctx, "sparse_reconstruction", 0.62, 0.65)

        # 5. OpenMVS InterfaceCOLMAP -> dense -> mesh -> refine -> texture
        interface = _which("InterfaceCOLMAP") or "InterfaceCOLMAP"
        self._run([
            interface,
            "--input-file", dense_dir,
            "--output-file", os.path.join(dense_dir, "scene.mvs"),
            "--image-folder", os.path.join(dense_dir, "images"),
        ], ctx, "dense_reconstruction", 0.65, 0.7)

        densify = _which("DensifyPointCloud") or "DensifyPointCloud"
        self._run([
            densify,
            os.path.join(dense_dir, "scene.mvs"),
            "--out-dir", dense_dir,
            "--resolution-level", "1",
            "--min-resolution", str(int(1024 * settings.mesh_density)),
        ], ctx, "dense_reconstruction", 0.7, 0.82)

        reconstruct = _which("ReconstructMesh") or "ReconstructMesh"
        self._run([
            reconstruct,
            os.path.join(dense_dir, "scene_dense.mvs"),
            "--out-dir", dense_dir,
        ], ctx, "surface_reconstruction", 0.82, 0.9)

        refine = _which("RefineMesh") or "RefineMesh"
        self._run([
            refine,
            os.path.join(dense_dir, "scene_dense_mesh.mvs"),
            "--out-dir", dense_dir,
        ], ctx, "mesh_cleanup", 0.9, 0.95)

        texture = _which("TextureMesh") or "TextureMesh"
        self._run([
            texture,
            os.path.join(dense_dir, "scene_dense_mesh_refine.mvs"),
            "--out-dir", dense_dir,
            "--texture-size", str(settings.texture_size),
        ], ctx, "texturing", 0.95, 0.99)

        # Load results.
        mesh_path = self._first_existing([
            os.path.join(dense_dir, "scene_dense_mesh_refine_texture.ply"),
            os.path.join(dense_dir, "scene_dense_mesh_refine.ply"),
            os.path.join(dense_dir, "scene_dense_mesh.ply"),
        ])
        dense_ply = os.path.join(dense_dir, "scene_dense.ply")
        mesh = None
        dense_pts = None
        if mesh_path and os.path.exists(mesh_path):
            try:
                import trimesh
                mesh = trimesh.load(mesh_path, process=False)
            except Exception:
                mesh = None
        if os.path.exists(dense_ply):
            try:
                import trimesh
                pc = trimesh.load(dense_ply, process=False)
                dense_pts = np.asarray(pc.vertices)
            except Exception:
                dense_pts = None

        cameras = self._parse_colmap_txt(txt_dir, image_dir)
        bus.log("COLMAP/OpenMVS reconstruction finished.", level="info")
        return ReconstructionResult(
            sparse_points=None, dense_points=dense_pts, cameras=cameras,
            stats={"engine": "colmap_openmvs", "mesh": mesh_path})

    # ------------------------------------------------------------------
    @staticmethod
    def _first_existing(paths: List[str]) -> Optional[str]:
        for p in paths:
            if os.path.exists(p):
                return p
        return None

    @staticmethod
    def _parse_colmap_txt(txt_dir: str, image_dir: str) -> List[Camera]:
        cameras: List[Camera] = []
        cameras_txt = os.path.join(txt_dir, "cameras.txt")
        images_txt = os.path.join(txt_dir, "images.txt")
        if not os.path.exists(cameras_txt) or not os.path.exists(images_txt):
            return cameras
        # camera_id -> (model, w, h, params)
        cam_params: dict = {}
        with open(cameras_txt) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                cid = int(parts[0])
                model = parts[1]
                w, h = int(parts[2]), int(parts[3])
                params = [float(x) for x in parts[4:]]
                cam_params[cid] = (model, w, h, params)
        with open(images_txt) as f:
            lines = [l for l in f if l.strip() and not l.startswith("#")]
        for i in range(0, len(lines), 2):
            head = lines[i].split()
            qw, qx, qy, qz = (float(head[1]), float(head[2]),
                              float(head[3]), float(head[4]))
            tx, ty, tz = float(head[5]), float(head[6]), float(head[7])
            cid = int(head[8])
            name = head[9]
            if cid not in cam_params:
                continue
            _, w, h, params = cam_params[cid]
            R = _quat_to_rotmat(qw, qx, qy, qz)
            K = _pinhole_K(params, w, h)
            path = os.path.join(image_dir, name)
            if not os.path.exists(path):
                path = name
            cameras.append(Camera(len(cameras), path, w, h, R,
                                  np.array([tx, ty, tz]), K,
                                  extra={"name": name, "camera_id": cid}))
        return cameras

    # ------------------------------------------------------------------
    def _run(self, cmd, ctx: ReconstructionContext, stage: str,
             start: float, end: float) -> None:
        ctx.check_cancel()
        bus = ctx.bus
        env = dict(os.environ)
        if not ctx.settings.use_gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        bus.stage(stage, " ".join(cmd[:3]))
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, text=True)
        frac = start
        try:
            for line in proc.stdout or []:
                if ctx.is_cancelled():
                    proc.terminate()
                    raise CancelledError("Cancelled during " + stage)
                m = re.search(r"(\d{1,3})%", line)
                if m:
                    pct = int(m.group(1)) / 100.0
                    frac = start + (end - start) * pct
                    bus.progress(frac, line.strip()[:120])
                if "error" in line.lower() and "0 error" not in line.lower():
                    bus.log(line.strip(), level="warning")
        finally:
            proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"{cmd[1]} failed (exit {proc.returncode}). "
                               f"Is COLMAP/OpenMVS installed?")
        bus.progress(end)


def _quat_to_rotmat(qw, qx, qy, qz) -> np.ndarray:
    """COLMAP (world->camera) quaternion to a 3x3 rotation matrix."""
    n = qw * qw + qx * qx + qy * qy + qz * qz
    if n == 0:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * qw, s * qx, s * qy
    xx, xy, xz = wx * qx, wx * qy, wx * qz
    yy, yz, zz = wy * qy, wy * qz, wz * qz
    xz2, yz2, wz2 = wx * qz, wy * qz, wz * qw
    return np.array([
        [1.0 - (yy + zz), xy - wz2, xz + yz2],
        [xy + wz2, 1.0 - (xx + zz), yz - xz2],
        [xz - yz2, yz + xz2, 1.0 - (xx + yy)],
    ], dtype=np.float64)


def _pinhole_K(params, w, h) -> np.ndarray:
    """Best-effort intrinsics for common COLMAP pinhole models."""
    if len(params) >= 4:
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    else:
        fx = fy = params[0] if params else 1.2 * w
        cx = w / 2.0
        cy = h / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
