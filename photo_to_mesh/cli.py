"""Headless entry point for local photo reconstruction."""
from __future__ import annotations

import argparse
import os
import sys

from .config import EnginePreference, QualityPreset, ReconstructionSettings
from .import_tools import import_images
from .logging_utils import EventBus, EventType
from .reconstruction.pipeline import run_reconstruction
from .export import export_model, SUPPORTED_FORMATS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="photo-to-mesh", description="Offline photo-to-mesh reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("reconstruct", help="Reconstruct photos on this machine")
    run.add_argument("--images", nargs="+", required=True, help="Image paths or directories")
    run.add_argument("--output", required=True, help="Output mesh path (format inferred from extension)")
    run.add_argument("--workdir", help="Directory for intermediate files (default: output directory / .photo-to-mesh)")
    run.add_argument("--quality", choices=[p.value for p in QualityPreset], default="low")
    run.add_argument("--engine", choices=[p.value for p in EnginePreference], default="auto")
    run.add_argument("--max-image-size", type=int, help="Maximum image dimension in pixels")
    run.add_argument("--features", type=int, help="Maximum features per image")
    run.add_argument("--no-dense", action="store_true")
    run.add_argument("--no-texture", action="store_true")
    args = parser.parse_args(argv)
    fmt = os.path.splitext(args.output)[1].lower().lstrip(".")
    if fmt not in SUPPORTED_FORMATS:
        parser.error("output extension must be one of: " + ", ".join(SUPPORTED_FORMATS))
    overrides = {"engine": EnginePreference(args.engine)}
    if args.max_image_size is not None: overrides["max_image_size"] = args.max_image_size
    if args.features is not None: overrides["num_features"] = args.features
    if args.no_dense: overrides["dense"] = False
    if args.no_texture: overrides["bake_texture"] = False
    settings = ReconstructionSettings.from_preset(QualityPreset(args.quality), **overrides)
    problems = settings.validate()
    if problems:
        parser.error("; ".join(problems))
    bus = EventBus()
    bus.subscribe(lambda e: print(f"[{e.type.value}] {e.message}", file=sys.stderr)
                  if e.type in (EventType.LOG, EventType.STAGE, EventType.ERROR) else None)
    try:
        image_set = import_images(args.images, bus=bus)
        if not image_set.records:
            raise ValueError("No images found")
        bad = [r.path for r in image_set if r.load_error]
        if bad:
            raise ValueError("Unreadable images: " + ", ".join(bad))
        output = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        workdir = args.workdir or os.path.join(os.path.dirname(output), ".photo-to-mesh")
        result = run_reconstruction(image_set, settings, workdir, bus=bus)
        if result.mesh is None or not len(result.mesh.faces):
            raise RuntimeError("Reconstruction produced no mesh; try more overlapping, well-lit photos")
        export_model(result.mesh, fmt, output)
        print(f"Saved {output} ({len(result.mesh.vertices)} vertices, {len(result.mesh.faces)} faces; "
              f"{len(result.cameras)}/{len(image_set)} cameras registered)")
        if len(image_set) == 1:
            print("Warning: a single photo produces a flat billboard, not reconstructed 3D.", file=sys.stderr)
        elif len(result.cameras) < len(image_set):
            print("Warning: some views did not register; the result may be incomplete.", file=sys.stderr)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Error: {exc or 'interrupted'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
