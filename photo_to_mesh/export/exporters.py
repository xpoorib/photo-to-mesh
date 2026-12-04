"""Model export to common 3D file formats."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import trimesh


SUPPORTED_FORMATS = ["obj", "ply", "stl", "glb", "gltf", "fbx"]


def _ensure_mesh(mesh) -> trimesh.Trimesh:
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("export requires a trimesh.Trimesh")
    return mesh


def export_obj(mesh, path: str, **kwargs) -> str:
    _ensure_mesh(mesh).export(path, file_type="obj")
    return path


def export_ply(mesh, path: str, binary: bool = True, **kwargs) -> str:
    _ensure_mesh(mesh).export(path, file_type="ply", encoding="binary" if binary else "ascii")
    return path


def export_stl(mesh, path: str, binary: bool = True, **kwargs) -> str:
    _ensure_mesh(mesh).export(path, file_type="stl" if binary else "stl_ascii")
    return path


def export_gltf(mesh, path: str, binary: bool = True, **kwargs) -> str:
    """Export glTF.  ``binary=True`` => a single .glb file."""
    _ensure_mesh(mesh).export(path)
    return path


def export_model(mesh, fmt: str, path: str, **kwargs) -> str:
    """Dispatch by format string (``obj|ply|stl|glb|gltf|fbx``)."""
    fmt = fmt.lower().lstrip(".")
    dispatch = {
        "obj": export_obj,
        "ply": export_ply,
        "stl": export_stl,
        "glb": export_gltf,
        "gltf": export_gltf,
        "fbx": export_fbx,
    }
    if fmt not in dispatch:
        raise ValueError(f"Unsupported format '{fmt}'. Use {SUPPORTED_FORMATS}")
    return dispatch[fmt](mesh, path, **kwargs)


def export_fbx(mesh, path: str, texture_path: Optional[str] = None,
               author: str = "Photo to Mesh") -> str:
    """Write a minimal ASCII FBX mesh. Geometry only; no material or texture.

    FBX support varies between importers; verify the result in your target tool.
    """
    mesh = _ensure_mesh(mesh)
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    vertices = ",".join(f"{v:.9g}" for v in verts.ravel())
    indices = ",".join(str(int(v)) for face in faces
                       for v in (face[0], face[1], -int(face[2]) - 1))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    content = f'''; FBX 7.4.0 project file
FBXHeaderExtension:  {{
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}}
Objects:  {{
    Geometry: 1000000, "Geometry::Mesh", "Mesh" {{
        Vertices: *{verts.size} {{ a: {vertices} }}
        PolygonVertexIndex: *{faces.size} {{ a: {indices} }}
    }}
    Model: 2000000, "Model::Mesh", "Mesh" {{
        Version: 232
    }}
}}
Connections:  {{
    C: "OO",1000000,2000000
    C: "OO",2000000,0
}}
'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
