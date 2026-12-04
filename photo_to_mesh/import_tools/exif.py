"""EXIF metadata extraction and focal-length estimation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

from PIL import Image, ExifTags

# 35mm equivalent sensor width in millimetres (full-frame).
_FULL_FRAME_WIDTH_MM = 36.0


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2:
            # Rational (numerator, denominator)
            num, den = value
            if den == 0:
                return None
            return num / den
        if isinstance(value, (int, float)):
            return float(value)
        return float(str(value).split("/")[0])
    except (ValueError, ZeroDivisionError, TypeError):
        return None


@dataclass
class FocalEstimation:
    """Estimated focal length, optionally in pixels for a given image width."""

    focal_35mm_mm: Optional[float]
    focal_mm: Optional[float]
    sensor_width_mm: Optional[float]
    focal_pixels: Optional[float]
    source: str  # "exif_35mm" | "exif_mm" | "default"


def read_exif(path: str) -> Dict[str, Any]:
    """Read a normalised EXIF dictionary from an image file.

    Missing fields simply aren't present in the returned dict.  Never raises
    for valid image files; returns an empty dict for files with no metadata.
    """
    info: Dict[str, Any] = {}
    try:
        with Image.open(path) as img:
            info["width"], info["height"] = img.size
            info["mode"] = img.mode
            info["format"] = img.format
            try:
                info["orientation"] = int(img.getexif().get(0x0112, 1))
            except Exception:
                info["orientation"] = 1

            exif = img.getexif()
            if not exif:
                return info

            tags = ExifTags.TAGS
            gps_ifd = {}
            try:
                gps_ifd = exif.get_ifd(0x8825)
            except Exception:
                gps_ifd = {}

            for tag_id, value in exif.items():
                name = tags.get(tag_id, str(tag_id))
                if name in ("Make", "Model", "DateTimeOriginal", "DateTime",
                            "FocalLength", "FocalLengthIn35mmFilm", "LensModel",
                            "ApertureValue", "FNumber", "ISOSpeedRatings",
                            "ExposureTime", "Flash", "WhiteBalance", "Software",
                            "ExposureProgram", "MeteringMode"):
                    info[name.lower()] = value

            # Human-readable GPS.
            lat = _exif_gps_coord(gps_ifd, "GPSLatitude", gps_ifd.get("GPSLatitudeRef"))
            lon = _exif_gps_coord(gps_ifd, "GPSLongitude", gps_ifd.get("GPSLongitudeRef"))
            if lat is not None and lon is not None:
                info["gps"] = {"lat": lat, "lon": lon,
                               "alt": _to_float(gps_ifd.get("GPSAltitude"))}
    except Exception as exc:  # pragma: no cover - defensive
        info["error"] = str(exc)
    return info


def _exif_gps_coord(gps_ifd: Dict, key: str, ref) -> Optional[float]:
    raw = gps_ifd.get(key)
    if not raw or len(raw) != 3:
        return None
    try:
        degrees = raw[0][0] / raw[0][1] if isinstance(raw[0], tuple) else float(raw[0])
        minutes = raw[1][0] / raw[1][1] if isinstance(raw[1], tuple) else float(raw[1])
        seconds = raw[2][0] / raw[2][1] if isinstance(raw[2], tuple) else float(raw[2])
    except (ZeroDivisionError, TypeError, IndexError):
        return None
    value = degrees + minutes / 60.0 + seconds / 3600.0
    if ref in (b"S", b"W", "S", "W"):
        value = -value
    return value


def estimate_focal_pixels(image_width: int, exif: Dict[str, Any],
                          default_sensor_width_mm: float = _FULL_FRAME_WIDTH_MM
                          ) -> FocalEstimation:
    """Estimate the camera focal length in pixels for SfM priors.

    Preference order:
    1. ``FocalLengthIn35mmFilm`` -> scaled by image width (most reliable).
    2. ``focal_mm`` together with an assumed sensor width.
    3. A sensible default (~1.2 * width) used by many SfM tools.
    """
    focal_35 = _to_float(exif.get("focallengthin35mmfilm"))
    focal_mm = _to_float(exif.get("focallength"))
    sensor_w = None
    focal_px = None
    source = "default"

    if focal_35 and image_width:
        focal_px = focal_35 / _FULL_FRAME_WIDTH_MM * image_width
        source = "exif_35mm"
        sensor_w = _FULL_FRAME_WIDTH_MM
    elif focal_mm and image_width:
        sensor_w = default_sensor_width_mm
        focal_px = focal_mm / sensor_w * image_width
        source = "exif_mm"
    else:
        # Reasonable fallback used when no EXIF is present (e.g. screenshots).
        focal_px = 1.2 * image_width
        source = "default"

    return FocalEstimation(
        focal_35mm_mm=focal_35,
        focal_mm=focal_mm,
        sensor_width_mm=sensor_w,
        focal_pixels=focal_px,
        source=source,
    )
