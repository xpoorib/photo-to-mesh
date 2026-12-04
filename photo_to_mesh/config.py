"""Configuration, quality presets and runtime settings.

All tunable parameters for the reconstruction pipeline live here so the UI,
CLI and tests share a single source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class QualityPreset(str, Enum):
    """Built-in quality levels used by *Quick Reconstruction*."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"


class EnginePreference(str, Enum):
    """Which reconstruction backend to prefer."""

    AUTO = "auto"
    COLMAP_OPENMVS = "colmap_openmvs"
    OPENCV = "opencv"


# Per-preset defaults.  ``max_image_size`` caps the long edge (px) so that very
# large photos are downscaled before processing (keeps memory/time bounded).
_PRESET_TABLE = {
    QualityPreset.LOW: dict(
        max_image_size=1024,
        num_features=2000,
        dense=False,
        mesh_density=0.5,
        texture_size=1024,
        outlier_ratio=0.1,
    ),
    QualityPreset.MEDIUM: dict(
        max_image_size=2048,
        num_features=8000,
        dense=True,
        mesh_density=1.0,
        texture_size=2048,
        outlier_ratio=0.05,
    ),
    QualityPreset.HIGH: dict(
        max_image_size=3072,
        num_features=16000,
        dense=True,
        mesh_density=1.5,
        texture_size=4096,
        outlier_ratio=0.03,
    ),
    QualityPreset.ULTRA: dict(
        max_image_size=4096,
        num_features=32000,
        dense=True,
        mesh_density=2.0,
        texture_size=8192,
        outlier_ratio=0.02,
    ),
}


@dataclass
class ReconstructionSettings:
    """Everything the reconstruction pipeline needs to know.

    ``Quick Reconstruction`` simply picks a :class:`QualityPreset`.  *Advanced*
    mode exposes every field below to the user.
    """

    quality: QualityPreset = QualityPreset.MEDIUM
    engine: EnginePreference = EnginePreference.AUTO
    max_image_size: int = 2048
    num_features: int = 8000
    dense: bool = True
    # Multi-view stereo depth range as a fraction of the scene diameter.
    depth_min: float = 0.2
    depth_max: float = 3.0
    mesh_density: float = 1.0
    texture_size: int = 2048
    outlier_ratio: float = 0.05
    # When True, ask the engine to use CUDA/OpenCL where supported.
    use_gpu: bool = True
    # How many worker processes/images to use in parallel.
    num_threads: int = 0  # 0 == auto (cpu count)
    # Cleanup steps to apply automatically after meshing.
    auto_cleanup: bool = True
    bake_texture: bool = True
    # Extra user-facing note shown in the UI.
    notes: str = field(default="", repr=False)

    @classmethod
    def from_preset(cls, preset: QualityPreset, **overrides) -> "ReconstructionSettings":
        """Build settings from a preset, allowing field overrides."""
        data = dict(_PRESET_TABLE[preset])
        data.update(overrides)
        data["quality"] = preset
        return cls(**data)

    @classmethod
    def quick(cls, preset: QualityPreset = QualityPreset.MEDIUM) -> "ReconstructionSettings":
        """One-click *Quick Reconstruction* settings."""
        return cls.from_preset(preset)

    def validate(self) -> List[str]:
        """Return a list of human-readable validation problems (empty == OK)."""
        problems: List[str] = []
        if self.max_image_size < 64:
            problems.append("max_image_size must be >= 64 pixels")
        if self.num_features < 100:
            problems.append("num_features must be >= 100")
        if not (0.0 < self.depth_min < self.depth_max):
            problems.append("depth_min must be positive and < depth_max")
        if not (0.0 < self.mesh_density <= 8.0):
            problems.append("mesh_density must be in (0, 8]")
        if self.texture_size not in (256, 512, 1024, 2048, 4096, 8192):
            problems.append("texture_size should be a power of two (256..8192)")
        if not (0.0 <= self.outlier_ratio <= 0.5):
            problems.append("outlier_ratio must be in [0, 0.5]")
        return problems


# Convenience constants used by CLI/UI defaults.
DEFAULT_TEXTURE_SIZES = [256, 512, 1024, 2048, 4096, 8192]
SUPPORTED_EXPORT_FORMATS = ["obj", "ply", "stl", "glb", "gltf", "fbx"]
