import os, sys, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sample_data.generate_sample import generate
from photo_to_mesh.import_tools import import_images
from photo_to_mesh.config import ReconstructionSettings, QualityPreset
from photo_to_mesh.logging_utils import EventBus
from photo_to_mesh.reconstruction.pipeline import run_reconstruction

out = tempfile.mkdtemp()
img_dir = os.path.join(out, "images")
paths = generate(img_dir, views=12, width=320, height=240, half=1.5)
print("generated", len(paths), "images")

bus = EventBus()
bus.subscribe(lambda e: print(f"[{e.type.value}] {e.message[:80]}") if e.type.value in ("stage","error","cancelled") else None)

iset = import_images(paths, bus=bus)
print("imageset:", iset.summary())

settings = ReconstructionSettings.from_preset(QualityPreset.LOW, num_features=600, dense=False, max_image_size=320, auto_cleanup=True)
t0 = time.time()
res = run_reconstruction(iset, settings, os.path.join(out, "work"), bus=bus)
print("elapsed", round(time.time()-t0,1), "s")
print("engine:", res.engine_name)
print("sparse pts:", None if res.sparse_points is None else res.sparse_points.shape)
print("cameras:", len(res.cameras))
if res.mesh is not None:
    print("mesh verts:", len(res.mesh.vertices), "faces:", len(res.mesh.faces))
    trimesh = __import__("trimesh")
    res.mesh.export(os.path.join(out, "example.obj"))
    print("saved example.obj")
else:
    print("NO MESH")
