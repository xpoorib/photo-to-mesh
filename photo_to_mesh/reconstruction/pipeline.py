"""End-to-end reconstruction pipeline orchestration.

Drives the shared stages for *any* engine:

    import -> engine.reconstruct -> surface reconstruction -> cleanup ->
    texture baking -> canonical mesh export

It emits :class:`PipelineEvent` objects through the :class:`EventBus`, supports
cancellation, and checkpoints intermediate results so a run can be resumed.
"""
from __future__ import annotations

import json
import os
import hashlib
from dataclasses import asdict
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..config import EnginePreference, ReconstructionSettings
from ..import_tools import ImageSet, import_images
from ..logging_utils import CancelledError, EventBus, ProgressContext
from ..meshing import build_mesh_from_points, billboard_from_image, cleanup_mesh
from ..texturing import bake_vertex_colors
from .colmap_engine import ColmapOpenMVSEngine
from .engine_base import ReconstructionContext, ReconstructionResult
from .opencv_engine import OpenCVFallbackEngine

MANIFEST_NAME = "pipeline_manifest.json"


@dataclass
class PipelineOutput:
    mesh: Optional[object] = None             # trimesh.Trimesh
    sparse_points: Optional[np.ndarray] = None
    dense_points: Optional[np.ndarray] = None
    cameras: List = field(default_factory=list)
    model_path: Optional[str] = None
    stats: dict = field(default_factory=dict)
    engine_name: Optional[str] = None


class Pipeline:
    """Runs the full pipeline for a chosen engine."""

    def __init__(self, settings: ReconstructionSettings, workdir: str,
                 bus: Optional[EventBus] = None,
                 is_cancelled: Callable[[], bool] = lambda: False,
                 resume: bool = False) -> None:
        self.settings = settings
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.bus = bus or EventBus()
        self.is_cancelled = is_cancelled
        self.resume = resume
        self._engine = self._select_engine()

    # -- engine selection -------------------------------------------------
    def _select_engine(self):
        pref = self.settings.engine
        colmap = ColmapOpenMVSEngine
        opencv = OpenCVFallbackEngine
        if pref == EnginePreference.COLMAP_OPENMVS:
            if colmap.available():
                return colmap()
            raise RuntimeError("COLMAP/OpenMVS requested but not installed.")
        if pref == EnginePreference.OPENCV:
            return opencv()
        # AUTO
        if colmap.available():
            self.bus.log("Using COLMAP + OpenMVS engine.", level="info")
            return colmap()
        self.bus.log("COLMAP not found — using built-in OpenCV engine.",
                     level="info")
        return opencv()

    # -- main entry -------------------------------------------------------
    def run(self, image_set: ImageSet) -> PipelineOutput:
        self.bus.log(f"Pipeline start · engine={self._engine.name} · "
                     f"images={len(image_set)} · quality={self.settings.quality.value}")
        problems = self.settings.validate()
        if problems:
            raise ValueError("; ".join(problems))
        if not image_set.records:
            raise ValueError("No images provided")
        if any(r.load_error for r in image_set):
            raise ValueError("One or more images could not be read")
        if len(image_set) == 1:
            self._engine = OpenCVFallbackEngine()
        ctx = ReconstructionContext(
            image_set=image_set, settings=self.settings, workdir=self.workdir,
            bus=self.bus, is_cancelled=self.is_cancelled)

        manifest = self._read_manifest()
        fingerprint = self._fingerprint(image_set)
        resumed = self.resume and manifest is not None and manifest.get("fingerprint") == fingerprint

        # 1. Reconstruction (engine specific).
        result = self._stage_reconstruct(ctx, manifest, resumed, image_set)

        # 2. Surface reconstruction.
        mesh = self._stage_meshing(result, image_set)

        if mesh is None or len(mesh.faces) == 0:
            raise RuntimeError("Not enough geometry to build a mesh")
        ctx.check_cancel()

        # 3. Cleanup.
        if self.settings.auto_cleanup and not result.stats.get("single_image"):
            with ProgressContext(self.bus, "mesh_cleanup", 0.90, 0.95) as sub:
                mesh = cleanup_mesh(
                    mesh,
                    decimate_ratio=(self.settings.mesh_density
                                    if self.settings.mesh_density < 1 else None),
                )
                sub(1.0)

        # 4. Texture baking.
        if self.settings.bake_texture and mesh is not None:
            self._stage_texture(mesh, result, image_set)

        # 5. Canonical mesh export.
        model_path = os.path.join(self.workdir, "model.obj")
        try:
            mesh.export(model_path)
        except Exception as exc:  # pragma: no cover
            self.bus.log(f"Could not export canonical mesh: {exc}", level="warning")
            model_path = None
        self._write_manifest({"stage": "done", "engine": self._engine.name,
                              "fingerprint": fingerprint})

        self.bus.done(f"Reconstruction complete · {0 if mesh is None else len(mesh.vertices)} vertices")
        return PipelineOutput(
            mesh=mesh,
            sparse_points=result.sparse_points,
            dense_points=result.dense_points,
            cameras=result.cameras,
            model_path=model_path,
            stats=result.stats,
            engine_name=self._engine.name,
        )

    # -- stages -----------------------------------------------------------
    def _stage_reconstruct(self, ctx, manifest, resumed, image_set):
        cached = os.path.join(self.workdir, "reconstruction_result.npz")
        if resumed and os.path.exists(cached):
            self.bus.log("Resuming from cached reconstruction.", level="info")
            return self._load_result(cached)
        with ProgressContext(self.bus, "reconstruction", 0.02, 0.88) as sub:
            result = self._engine.reconstruct(ctx)
            sub(1.0)
        # Cache for resume.
        try:
            cam_rows = []
            for c in result.cameras:
                cam_rows.append((c.image_idx, c.path, c.width, c.height,
                                 c.R, c.t, c.K))
            np.savez_compressed(
                cached,
                sparse=(result.sparse_points if result.sparse_points is not None
                        else np.zeros((0, 3))),
                dense=(result.dense_points if result.dense_points is not None
                       else np.zeros((0, 3))),
                engine=np.array(self._engine.name),
                single=np.array(bool(result.stats.get("single_image", False))),
                cameras=np.array(cam_rows, dtype=object),
            )
        except Exception:  # pragma: no cover
            pass
        return result

    def _stage_meshing(self, result, image_set):
        self.bus.stage("surface_reconstruction", "Building surface mesh")
        if getattr(result, "stats", {}).get("single_image"):
            # Honest approximate result for a single photo.
            rec = image_set.records[0] if image_set.records else None
            return self._single_image_mesh(rec)
        points = result.dense_points if result.dense_points is not None else result.sparse_points
        if points is None or len(points) < 4:
            self.bus.error("Not enough geometry to build a mesh.")
            return None
        mesh = build_mesh_from_points(points, mesh_density=self.settings.mesh_density)
        self.bus.preview("Surface reconstruction complete",
                         {"vertices": 0 if mesh is None else int(mesh.vertices.shape[0])})
        return mesh

    def _single_image_mesh(self, rec):
        import cv2
        self.bus.log("Building approximate single-photo billboard mesh.",
                     level="warning")
        if rec is None:
            return None
        img = cv2.imread(rec.path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return billboard_from_image(img, max_dim=512)

    def _stage_texture(self, mesh, result, image_set):
        with ProgressContext(self.bus, "texturing", 0.95, 0.99) as sub:
            if not result.cameras:
                return
            import cv2
            imgs = [cv2.imread(c.path, cv2.IMREAD_COLOR) for c in result.cameras]
            if any(im is None for im in imgs):
                return
            try:
                baked = bake_vertex_colors(mesh, result.cameras, imgs, progress=sub)
                # copy colours back onto the original mesh object
                mesh.visual.vertex_colors = baked.visual.vertex_colors
            except Exception as exc:  # pragma: no cover
                self.bus.log(f"Texture baking skipped: {exc}", level="warning")

    # -- checkpoint helpers ----------------------------------------------
    def _fingerprint(self, image_set):
        inputs = []
        for record in image_set:
            stat = os.stat(record.path)
            inputs.append((os.path.abspath(record.path), stat.st_size, stat.st_mtime_ns))
        data = {"inputs": inputs, "settings": asdict(self.settings), "engine": self._engine.name}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def _read_manifest(self):
        p = os.path.join(self.workdir, MANIFEST_NAME)
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _write_manifest(self, data: dict) -> None:
        try:
            with open(os.path.join(self.workdir, MANIFEST_NAME), "w") as f:
                json.dump(data, f)
        except Exception:  # pragma: no cover
            pass

    def _load_result(self, path):
        from .engine_base import Camera
        data = np.load(path, allow_pickle=True)
        engine = str(data["engine"])
        single = bool(data["single"])
        cams = []
        for row in data["cameras"]:
            idx, p, w, h, R, t, K = row
            cams.append(Camera(int(idx), str(p), int(w), int(h),
                               np.asarray(R), np.asarray(t).ravel(), np.asarray(K)))
        result = ReconstructionResult(
            sparse_points=None if data["sparse"].shape[0] == 0 else data["sparse"],
            dense_points=None if data["dense"].shape[0] == 0 else data["dense"],
            cameras=cams,
            stats={"engine": engine, "resumed": True, "single_image": single})
        return result


def run_reconstruction(images, settings: ReconstructionSettings, workdir: str,
                       bus: Optional[EventBus] = None,
                       is_cancelled: Callable[[], bool] = lambda: False,
                       resume: bool = False) -> PipelineOutput:
    """Convenience: accept image paths or an :class:`ImageSet` and run."""
    if isinstance(images, ImageSet):
        image_set = images
    else:
        image_set = import_images(list(images), bus=bus)
    pipe = Pipeline(settings, workdir, bus=bus, is_cancelled=is_cancelled,
                    resume=resume)
    return pipe.run(image_set)
