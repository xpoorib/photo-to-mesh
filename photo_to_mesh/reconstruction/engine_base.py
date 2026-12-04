"""Shared types and the engine contract."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np


@dataclass
class Camera:
    """A recovered camera pose and intrinsics (camera-from-world convention)."""

    image_idx: int
    path: str
    width: int
    height: int
    # Extrinsics: world point X_w relates to camera point X_c via X_c = R @ X_w + t
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)
    K: np.ndarray  # (3, 3) intrinsics
    # Optional metadata (COLMAP camera id, prior focal length, …).
    extra: Dict[str, Any] = field(default_factory=dict)

    def project(self, points_world: np.ndarray) -> np.ndarray:
        """Project N world points to 2D image coordinates (float)."""
        pts = (self.R @ points_world.T + self.t[:, None]).T
        pts = pts / pts[:, 2:3]
        uv = (self.K @ pts.T).T
        return uv[:, :2]


@dataclass
class ReconstructionResult:
    """Everything a reconstruction engine produces."""

    sparse_points: Optional[np.ndarray] = None   # (N, 3)
    dense_points: Optional[np.ndarray] = None    # (M, 3)
    cameras: List[Camera] = field(default_factory=list)
    # Per-image 2D keypoints for preview/debug (list of (N,2) arrays).
    keypoints: List[Optional[np.ndarray]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def point_count(self) -> int:
        if self.sparse_points is None:
            return 0
        return int(self.sparse_points.shape[0])


@dataclass
class ReconstructionContext:
    """Everything an engine needs to run a reconstruction."""

    image_set: Any  # ImageSet
    settings: Any   # ReconstructionSettings
    workdir: str
    bus: Any        # EventBus
    # Callable returning True when the user requested cancellation.
    is_cancelled: Callable[[], bool] = lambda: False

    def check_cancel(self) -> None:
        if self.is_cancelled():
            from ..logging_utils import CancelledError
            raise CancelledError("Reconstruction cancelled by user")


class ReconstructionEngine(ABC):
    """Engine contract.  Subclasses implement :meth:`reconstruct`."""

    #: Human readable engine name.
    name: str = "engine"

    @staticmethod
    def available() -> bool:
        """Whether this engine can run in the current environment."""
        return False

    @abstractmethod
    def reconstruct(self, ctx: ReconstructionContext) -> ReconstructionResult:
        """Run the engine and return a :class:`ReconstructionResult`."""
        raise NotImplementedError
