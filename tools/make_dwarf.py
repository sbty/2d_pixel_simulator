"""Build a stylized T-pose dwarf from primitives (vertex colored) and export it as glb.

usage: blender -b --factory-startup -P tools/make_dwarf.py -- --out out/models/dwarf.glb
Faces -Y, feet on z=0, about 1 unit tall. Colors are written as linear float vertex colors
(spec-compliant glTF), so render with --vcol-gamma 1.0.
"""
import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser(prog="make_dwarf.py")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args(argv)


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c] + [1.0]


SKIN, BEARD, TUNIC, PANTS = srgb("#e0a47a"), srgb("#c4501e"), srgb("#3f6e3a"), srgb("#6b4a2e")
BOOT, BELT, BUCKLE, METAL, HORN = srgb("#3a2618"), srgb("#4a2e1a"), srgb("#e0b030"), srgb("#8a96a3"), srgb("#efe6cf")

bm = bmesh.new()
face_colors = []


def part(color, make, matrix):
    before = set(bm.faces)
    make()
    new_verts = {v for f in bm.faces if f not in before for v in f.verts}
    bmesh.ops.transform(bm, matrix=matrix, verts=list(new_verts))
    face_colors.extend([(f, color) for f in bm.faces if f not in before])


def sphere(color, loc, scale, segs=16):
    part(color, lambda: bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=segs // 2, radius=1.0),
         Matrix.Translation(loc) @ Matrix.Diagonal((*scale, 1)))


def cyl(color, start, end, r1, r2=None, segs=12):
    """cone/cylinder from start to end."""
    start, end = Vector(start), Vector(end)
    axis = end - start
    rot = Vector((0, 0, 1)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
    part(color, lambda: bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1,
                                              radius2=r2 if r2 is not None else r1, depth=axis.length),
         Matrix.Translation((start + end) / 2) @ rot)


def box(color, loc, size):
    part(color, lambda: bmesh.ops.create_cube(bm, size=1.0), Matrix.Translation(loc) @ Matrix.Diagonal((*size, 1)))


for s in (1, -1):
    box(BOOT, (s * 0.1, -0.025, 0.045), (0.11, 0.17, 0.09))           # boots
    cyl(PANTS, (s * 0.1, 0, 0.15), (s * 0.1, 0, 0.31), 0.06)          # thighs
    cyl(PANTS, (s * 0.1, 0, 0.08), (s * 0.1, 0, 0.16), 0.054)         # shins
    cyl(TUNIC, (s * 0.17, 0, 0.575), (s * 0.33, 0, 0.575), 0.065, 0.055)  # sleeves
    cyl(SKIN, (s * 0.33, 0, 0.575), (s * 0.45, 0, 0.575), 0.045)      # forearms
    sphere(SKIN, (s * 0.485, 0, 0.575), (0.05, 0.045, 0.045), 10)     # hands
    sphere(METAL, (s * 0.2, 0, 0.6), (0.085, 0.08, 0.06), 10)         # pauldrons
    sphere(SKIN, (s * 0.13, -0.01, 0.75), (0.025, 0.02, 0.04), 8)     # ears
    cyl(HORN, (s * 0.12, 0, 0.83), (s * 0.19, 0, 0.93), 0.04, 0.014, 8)  # helmet horns
    sphere(srgb("#1a1410"), (s * 0.045, -0.115, 0.775), (0.016, 0.01, 0.016), 6)  # eyes

cyl(TUNIC, (0, 0, 0.26), (0, 0, 0.62), 0.215, 0.19, 16)              # torso / tunic
cyl(TUNIC, (0, 0, 0.22), (0, 0, 0.32), 0.235, 0.215, 16)              # tunic skirt
cyl(BELT, (0, 0, 0.35), (0, 0, 0.405), 0.222, 0.218, 16)              # belt
box(BUCKLE, (0, -0.222, 0.378), (0.07, 0.02, 0.05))                   # buckle
sphere(SKIN, (0, 0, 0.75), (0.13, 0.125, 0.135))                      # head
sphere(SKIN, (0, -0.13, 0.735), (0.035, 0.035, 0.04), 8)              # nose
sphere(METAL, (0, 0, 0.79), (0.145, 0.14, 0.115))                     # helmet
cyl(BEARD, (0, -0.07, 0.72), (0, -0.13, 0.4), 0.13, 0.03, 12)        # beard
sphere(BEARD, (0, -0.09, 0.7), (0.12, 0.06, 0.06), 10)                # moustache/cheeks

mesh = bpy.data.meshes.new("dwarf")
bm.to_mesh(mesh)
attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
index_color = {f.index: c for f, c in face_colors}
for poly in mesh.polygons:
    for li in poly.loop_indices:
        attr.data[li].color = index_color[poly.index]
mesh.color_attributes.active_color = attr
bm.free()

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
obj = bpy.data.objects.new("dwarf", mesh)
bpy.context.scene.collection.objects.link(obj)
for p in mesh.polygons:
    p.use_smooth = False
args.out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(args.out.resolve()), export_format="GLB", export_vertex_color="ACTIVE",
                          export_yup=True)
print(f"exported {args.out}: {len(mesh.vertices)} verts")
