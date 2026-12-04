"""Capture-quality analysis: blur, duplicates and guidance.

These helpers run entirely on the CPU with OpenCV / NumPy — no network, no AI.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # OpenCV is the expected backend; keep import deferred-friendly.
    import cv2
except Exception:  # pragma: no cover - opencv always installed in practice
    cv2 = None


# Heuristic Laplacian-variance thresholds (tuned for typical phone/DSLR photos
# downscaled to ~1024 px on the long edge).  Scores below this are "blurry".
BLUR_THRESHOLD = 80.0


def estimate_blur(image_bgr: np.ndarray, threshold: float = BLUR_THRESHOLD):
    """Return ``(score, is_blurry)`` for a BGR image.

    *score* is the variance of the Laplacian (higher == sharper).  The return
    value is a plain tuple so it is trivially testable.
    """
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("OpenCV is required for blur detection")
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    gray = gray.astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    score = float(np.var(lap))
    return score, score < threshold


def perceptual_hash(image_bgr: np.ndarray, hash_size: int = 8) -> str:
    """Compute an average (aHash) perceptual hash as a hex string.

    Robust to resizing and mild colour/contrast changes — ideal for finding
    near-duplicate photos.
    """
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("OpenCV is required for perceptual hashing")
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    mean = small.mean()
    bits = small.flatten() > mean
    # Pack bits into a hex string.
    int_val = 0
    for b in bits:
        int_val = (int_val << 1) | int(b)
    return format(int_val, "x").zfill(hash_size * hash_size // 4)


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Hamming distance between two equal-length hex hashes."""
    if len(hash_a) != len(hash_b):
        raise ValueError("hashes must have equal length")
    a = int(hash_a, 16)
    b = int(hash_b, 16)
    return bin(a ^ b).count("1")


def find_duplicate_groups(records: Sequence[Dict[str, object]],
                          hash_key: str = "phash",
                          threshold: int = 6) -> List[List[int]]:
    """Group record indices whose perceptual hashes are within ``threshold``.

    Returns a list of groups (each a list of indices into ``records``); the
    first index of each group is the "keep" image.  Singletons are omitted.
    """
    n = len(records)
    visited = [False] * n
    groups: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        group = [i]
        visited[i] = True
        for j in range(i + 1, n):
            if visited[j]:
                continue
            if hamming_distance(str(records[i][hash_key]), str(records[j][hash_key])) <= threshold:
                group.append(j)
                visited[j] = True
        if len(group) > 1:
            groups.append(group)
    return groups


def capture_guidance(records: Sequence[Dict[str, object]],
                     overlap_score: Optional[float] = None) -> List[Dict[str, str]]:
    """Produce human-readable capture-quality suggestions.

    ``records`` are dicts produced by :class:`ImageRecord` (or anything with the
    same keys).  ``overlap_score`` is an optional 0..1 measure of how well
    neighbouring images overlap, as computed later by the matcher.
    """
    tips: List[Dict[str, str]] = []
    n = len(records)

    if n == 0:
        tips.append({"level": "error", "title": "No images",
                     "detail": "Add at least one photo to begin."})
        return tips

    if n == 1:
        tips.append({
            "level": "warning",
            "title": "Single photo = approximate / partial 3D only",
            "detail": ("One photo can only yield an approximate or partial 3D "
                       "result. Capture 20–60 overlapping photos from many "
                       "angles for a high-quality model."),
        })

    if 1 < n < 8:
        tips.append({
            "level": "warning",
            "title": "Few images",
            "detail": ("Only %d photos. Aim for 20–60 well-overlapping shots "
                       "for robust geometry." % n),
        })

    blurry = [r for r in records if r.get("is_blurry")]
    if blurry:
        names = ", ".join(str(r.get("filename", "?")) for r in blurry[:5])
        tips.append({
            "level": "warning",
            "title": "%d blurry image(s)" % len(blurry),
            "detail": ("Blurry shots weaken feature matching: %s. Use a tripod "
                       "or faster shutter speed." % names),
        })

    dup_groups = find_duplicate_groups(records)
    if dup_groups:
        tips.append({
            "level": "info",
            "title": "%d duplicate group(s) found" % len(dup_groups),
            "detail": ("Near-duplicate photos add little geometry. Keep one per "
                       "group unless they differ in exposure."),
        })

    # Exposure consistency (mean luminance across images).
    means = [r.get("mean_luma") for r in records if r.get("mean_luma") is not None]
    if len(means) >= 3:
        spread = max(means) - min(means)
        if spread > 60:  # out of 255
            tips.append({
                "level": "info",
                "title": "Inconsistent exposure",
                "detail": ("Large brightness differences between shots can hurt "
                           "matching. Use manual exposure / fixed lighting."),
            })

    # Focal length consistency.
    focals = [r.get("focal_35mm_mm") for r in records
              if r.get("focal_35mm_mm") is not None]
    if len(focals) >= 2 and max(focals) - min(focals) > 5:
        tips.append({
            "level": "info",
            "title": "Changing focal length",
            "detail": ("Zoom changed between shots. Keep a fixed focal length "
                       "for best calibration."),
        })

    if overlap_score is not None and overlap_score < 0.25:
        tips.append({
            "level": "warning",
            "title": "Low image overlap",
            "detail": ("Neighbouring photos share little viewpoint overlap. "
                       "Take shots ~60–80%% apart around the object."),
        })

    if not tips:
        tips.append({
            "level": "success",
            "title": "Looks good",
            "detail": ("%d images with healthy overlap. Ready to reconstruct." % n),
        })
    return tips
