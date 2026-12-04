"""Photo to Mesh — offline photogrammetry desktop application.

A fast, user-friendly tool that turns overlapping photos into editable 3D
models entirely on the user's device. It uses classical computer-vision
photogrammetry (feature detection, structure-from-motion, dense
reconstruction, meshing, and texturing) and never uploads images or relies on
a cloud service.

The package is organised into independent, testable modules:

* ``import_tools``  – EXIF reading, blur / duplicate detection, capture guidance
* ``reconstruction`` – pipeline orchestration + COLMAP/OpenMVS and OpenCV engines
* ``meshing``       – surface reconstruction and mesh cleanup helpers
* ``texturing``     – offline texture baking (no generative AI)
* ``export``        – OBJ / PLY / STL / GLB / glTF / FBX exporters
* ``ai_cleanup``    – local, AI-free mesh & image cleanup tools
* ``ui``            – optional desktop interface with wireframe preview
* ``cli``           – headless command-line interface

Typical entry points
---------------------
* GUI:      ``python -m photo_to_mesh`` or ``photo-to-mesh-gui``
* Headless: ``photo-to-mesh reconstruct --images ./photos --output ./out``
"""

from . import config

__version__ = "0.1.0"
__author__ = "Photo to Mesh contributors"
__license__ = "MIT"

__all__ = ["config", "__version__"]
