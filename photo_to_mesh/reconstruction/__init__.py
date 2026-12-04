"""Reconstruction engines and the pipeline that drives them.

The :class:`~photo_to_mesh.reconstruction.pipeline.Pipeline` is engine
agnostic.  Two engines ship today:

* :class:`~photo_to_mesh.reconstruction.colmap_engine.ColmapOpenMVSEngine` —
  the high-quality primary backend (COLMAP + OpenMVS via subprocess).  Used
  when those binaries are installed on the system.
* :class:`~photo_to_mesh.reconstruction.opencv_engine.OpenCVFallbackEngine` —
  a fully offline classical pipeline built on OpenCV / NumPy / SciPy.  It runs
  anywhere OpenCV is available and is the default when COLMAP isn't present.
"""
from .engine_base import (
    Camera,
    ReconstructionContext,
    ReconstructionEngine,
    ReconstructionResult,
)
from .opencv_engine import OpenCVFallbackEngine
from .colmap_engine import ColmapOpenMVSEngine
from .pipeline import Pipeline, run_reconstruction

__all__ = [
    "Camera",
    "ReconstructionContext",
    "ReconstructionEngine",
    "ReconstructionResult",
    "OpenCVFallbackEngine",
    "ColmapOpenMVSEngine",
    "Pipeline",
    "run_reconstruction",
]
