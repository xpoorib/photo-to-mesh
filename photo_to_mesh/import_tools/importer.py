"""The :class:`ImageSet` container produced by the import step."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..logging_utils import EventBus
from .exif import read_exif, estimate_focal_pixels
from .quality import estimate_blur, perceptual_hash, capture_guidance

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


def _load_bgr(path: str) -> Optional[np.ndarray]:
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


@dataclass
class ImageRecord:
    """Per-image metadata gathered at import time."""

    path: str
    filename: str
    width: int = 0
    height: int = 0
    exif: Dict = field(default_factory=dict)
    blur_score: float = 0.0
    is_blurry: bool = False
    phash: str = ""
    focal_35mm_mm: Optional[float] = None
    focal_pixels: Optional[float] = None
    mean_luma: Optional[float] = None
    load_error: Optional[str] = None

    @property
    def size(self):  # (w, h) tuple convenience
        return self.width, self.height


class ImageSet:
    """An ordered collection of imported images plus analysis results."""

    def __init__(self, records: Optional[List[ImageRecord]] = None) -> None:
        self.records: List[ImageRecord] = list(records or [])

    # -- construction -----------------------------------------------------
    @classmethod
    def from_paths(cls, paths: Sequence[str], bus: Optional[EventBus] = None
                   ) -> "ImageSet":
        return import_images(list(paths), bus=bus)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    @property
    def paths(self) -> List[str]:
        return [r.path for r in self.records]

    def load_image(self, idx: int) -> Optional[np.ndarray]:
        return _load_bgr(self.records[idx].path)

    # -- analysis ---------------------------------------------------------
    def analyze(self, bus: Optional[EventBus] = None, max_size: int = 1024):
        """Run EXIF, blur, duplicate and focal analysis on every record.

        ``max_size`` caps the long edge used for the (cheap) analysis pass so
        very large photos don't slow import.
        """
        import cv2

        for i, rec in enumerate(self.records):
            if bus:
                bus.progress((i + 1) / max(1, len(self.records)),
                             f"Analysing {rec.filename}")
            if rec.load_error:
                continue
            img = _load_bgr(rec.path)
            if img is None:
                rec.load_error = "unreadable image"
                continue
            h, w = img.shape[:2]
            rec.width, rec.height = w, h
            rec.exif = read_exif(rec.path)
            rec.focal_35mm_mm = rec.exif.get("focallengthin35mmfilm")
            focal = estimate_focal_pixels(w, rec.exif)
            rec.focal_pixels = focal.focal_pixels

            # Downscale for fast analysis only.
            scale = min(1.0, max_size / max(w, h)) if max(w, h) > max_size else 1.0
            small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale)))
                               ) if scale < 1.0 else img
            score, blurry = estimate_blur(small)
            rec.blur_score = float(score)
            rec.is_blurry = bool(blurry)
            rec.phash = perceptual_hash(small)
            rec.mean_luma = float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))

        if bus:
            bus.done("Import analysis complete")

    def duplicate_groups(self, threshold: int = 6) -> List[List[int]]:
        from .quality import find_duplicate_groups
        recs = [r.__dict__ for r in self.records]
        return find_duplicate_groups(recs, threshold=threshold)

    def guidance(self, overlap_score: Optional[float] = None) -> List[Dict[str, str]]:
        recs = [r.__dict__ for r in self.records]
        return capture_guidance(recs, overlap_score=overlap_score)

    def warn_single_photo(self) -> bool:
        return len(self.records) == 1

    def summary(self) -> Dict[str, object]:
        return {
            "count": len(self.records),
            "blurry": sum(1 for r in self.records if r.is_blurry),
            "with_exif": sum(1 for r in self.records if r.exif.get("focallengthin35mmfilm")),
            "duplicate_groups": len(self.duplicate_groups()),
            "total_pixels": sum(r.width * r.height for r in self.records),
        }


def import_images(paths: Sequence[str],
                  bus: Optional[EventBus] = None) -> ImageSet:
    """Build an :class:`ImageSet` from file paths (expanding directories)."""
    expanded: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith(_IMAGE_EXTENSIONS):
                        expanded.append(os.path.join(root, f))
        elif os.path.isfile(p):
            expanded.append(p)
        else:
            if bus:
                bus.log(f"Skipping missing path: {p}", level="warning")
    if bus:
        bus.log(f"Importing {len(expanded)} image(s)")
    records = [ImageRecord(path=p, filename=os.path.basename(p)) for p in expanded]
    imageset = ImageSet(records)
    imageset.analyze(bus=bus)
    return imageset
