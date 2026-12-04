# Photo to Mesh

An experimental, offline photogrammetry tool for turning overlapping photographs into a mesh. It includes a command-line interface, an optional PySide6 desktop interface with an orbitable wireframe preview, and a classical OpenCV fallback pipeline. Photos stay on your machine; no model or cloud service is required.

## Install

Python 3.10+ is required. Create a virtual environment, then:

```sh
python -m pip install -e .          # command line
python -m pip install -e '.[gui]'   # optional desktop interface
python -m pip install -e '.[test]'  # tests
```

## Use

```sh
photo-to-mesh reconstruct --images ./photos --output ./output/model.ply
# e.g. cap CPU and image size:
photo-to-mesh reconstruct --images ./photos --output ./output/model.glb \
  --quality low --engine opencv --max-image-size 1024 --no-dense
photo-to-mesh reconstruct --help
```

`--images` accepts one or more files or directories. The CLI creates a `.photo-to-mesh` working directory beside the output unless `--workdir` is supplied. Output formats: OBJ, PLY, STL, GLB, glTF and experimental geometry-only ASCII FBX. glTF may also create `.bin` files beside the output; keep them together. STL does not carry vertex colors. Vertex-color support in OBJ and FBX varies by importer.

For the desktop application, install the `gui` extra and run `photo-to-mesh-gui` or `python -m photo_to_mesh` without arguments. Add images, choose a quality, reconstruct, drag to rotate the wireframe, then export. Cancellation is cooperative and may wait for a running native operation to finish.

### Capture tips

Use many sharp, evenly lit photos with substantial overlap while moving around the object. Include distinct non-repeating texture, avoid shiny or transparent surfaces and motion blur, and keep the object and lighting still. A single image cannot recover true 3D: the application returns a flat colored billboard instead.

### Limitations

* The OpenCV engine estimates camera intrinsics and may register only a subset of images, produce inaccurate poses, or fail on low texture, repeated patterns, planar scenes, wide baselines or poor overlap. Check the camera count and inspect the result; success does not guarantee accuracy. In one small synthetic 16-view run only three cameras registered. The generated mesh is an approximation, not a faithful or dimensionally accurate scan.
* OpenCV surface reconstruction uses a planar Delaunay surface or convex hull; it cannot reliably reproduce concavities. Texture baking uses vertex colors rather than a full UV atlas and does not perform occlusion testing.
* The COLMAP/OpenMVS integration is experimental and requires all of `colmap`, `InterfaceCOLMAP`, `DensifyPointCloud`, `ReconstructMesh`, `RefineMesh` and `TextureMesh` on PATH. It has not been validated in this environment. `auto` selects it when those executables are found; use `--engine opencv` to force the local fallback. Tool versions and GPU configuration can affect compatibility.
* The optional desktop preview is a simplified wireframe, not a full material viewer. FBX is geometry-only and may not import in every application.
* Programmatic `resume=True` uses a local cached reconstruction keyed to image paths, size, modification time, settings and engine. Treat the work directory as trusted: its NumPy cache contains pickled objects. Do not load caches from untrusted sources.

## Development

```sh
python -m pytest -q
python tests/_smoke.py  # slower synthetic multi-image exercise
python -m sample_data.generate_sample --out /tmp/ptm-sample --views 16
```

Run from a checkout to use the sample generator. It renders a synthetic textured cube and writes its camera metadata alongside the images. The smoke test is a pipeline exercise, not a reconstruction-accuracy guarantee.

## Docker (CLI)

```sh
docker build -t photo-to-mesh .
docker run --rm -v "$PWD/photos:/input:ro" -v "$PWD/output:/output" photo-to-mesh \
  reconstruct --images /input --output /output/model.ply --engine opencv --no-dense
```

The container does not include the desktop UI or COLMAP/OpenMVS.
