"""Offline texture baking.

Projects the input photos onto the reconstructed mesh to colour it, using
classical multi-view projection — no generative AI, no cloud.  Vertex-colour
baking is the robust default; UV-atlas baking is used when an unwrapper is
available.
"""
from .texture import bake_vertex_colors, bake_texture, unwrap_uv

__all__ = ["bake_vertex_colors", "bake_texture", "unwrap_uv"]
