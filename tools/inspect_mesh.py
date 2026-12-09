"""Print mesh stats and save a quick front/side preview (vertex-colored point splat, no GPU needed).

usage: python inspect_mesh.py mesh.glb [mesh2.glb ...]
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def splat(verts, colors, axes, size=256):
    # orthographic point splat with a simple z-buffer; axes = (u, v, depth)
    u, v, d = verts[:, axes[0]], verts[:, axes[1]], verts[:, axes[2]]
    lo, hi = verts.min(0), verts.max(0)
    span = (hi - lo).max()
    px = ((u - lo[axes[0]]) / span * (size - 1)).astype(int)
    py = ((hi[axes[1]] - v) / span * (size - 1)).astype(int)
    img = np.full((size, size, 3), 40, np.uint8)
    zbuf = np.full((size, size), -np.inf)
    for x, y, z, c in zip(px, py, d, colors):
        if z > zbuf[y, x]:
            zbuf[y, x] = z
            img[y, x] = c
    return img


for path in map(Path, sys.argv[1:]):
    mesh = trimesh.load(path, force="mesh")
    print(f"{path.name}: verts={len(mesh.vertices)} faces={len(mesh.faces)} "
          f"watertight={mesh.is_watertight} volume={mesh.volume:.4f} "
          f"extents={np.round(mesh.extents, 3).tolist()}")
    visual = mesh.visual if hasattr(mesh.visual, "vertex_colors") else mesh.visual.to_color()
    colors = visual.vertex_colors[:, :3]
    if np.ptp(colors, axis=0).max() == 0:
        # untextured mesh: shade by normal so the shape is readable
        shade = (np.abs(mesh.vertex_normals) @ [0.3, 0.5, 0.7]).clip(0, 1)
        colors = np.repeat((60 + shade * 195).astype(np.uint8)[:, None], 3, axis=1)
    v = np.asarray(mesh.vertices)
    views = [splat(v, colors, (0, 1, 2)), splat(v, colors, (2, 1, 0)), splat(v, colors, (0, 2, 1))]
    out = path.with_suffix(".preview.png")
    Image.fromarray(np.concatenate(views, axis=1)).save(out)
    print(f"  preview -> {out}")
