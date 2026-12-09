"""Render a mesh (glb/gltf/obj/fbx) or a rigged .blend as low-res toon sprites from N directions with Blender.

usage:
  blender -b --factory-startup -P tools/render_sprites.py -- mesh.glb --out out/sprites/name
          [--size 64] [--dirs 8] [--elev 30] [--rot X,Y,Z] [--color #c8c8c8] [--shadows]
  blender -b rig.blend -P tools/render_sprites.py -- --out out/sprites/name [--clips idle walk]

Writes <out>/raw/<clip>_d<yaw>_f<index>.png (aliased, transparent background) and <out>/meta.json.
A static mesh gives one clip named "static". With a .blend, every action of the armature becomes a clip
(or only --clips); an action's "step" / "loop" custom properties (set by rig_animate.py) pick the frames.
The camera and the light stay fixed and are fitted to every frame of every clip, so the feet stay on the same
pixel row across clips. The model turns instead of the camera, so lighting is identical for every direction.
Direction 0 is the model's front; each next one turns it 360/dirs CCW seen from above.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser(prog="render_sprites.py")
parser.add_argument("mesh", type=Path, nargs="?", help="omit to use the .blend opened by Blender")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--clips", nargs="+", help="actions to render (default: all)")
parser.add_argument("--size", type=int, default=64, help="sprite width/height in pixels")
parser.add_argument("--dirs", type=int, default=8)
parser.add_argument("--yaws", type=int, nargs="+", help="explicit turntable angles instead of --dirs (e.g. 90 = side view)")
parser.add_argument("--elev", type=float, default=30.0, help="camera elevation in degrees (0 = side view)")
parser.add_argument("--rot", default="0,0,0", help="fix-up rotation in degrees X,Y,Z applied after import")
parser.add_argument("--pad", type=int, default=2, help="empty pixels kept around the model (room for outlines)")
parser.add_argument("--color", default="#c8c8c8", help="base color for parts without texture/vertex color")
parser.add_argument("--shadows", action="store_true", help="enable cast shadows (noisy at tiny sizes)")
parser.add_argument("--vcol-gamma", type=float, default=2.2,
                    help="gamma applied to vertex colors; 2.2 for trimesh exports (TripoSR) that store sRGB "
                         "in COLOR_0, 1.0 for spec-compliant glTF")
args = parser.parse_args(argv)


def hex_to_linear(h):
    h = h.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb] + [1.0]


# ---------------------------------------------------------------- import
for obj in list(bpy.data.objects):
    if args.mesh or obj.type in ("CAMERA", "LIGHT"):
        bpy.data.objects.remove(obj)

suffix = args.mesh.suffix.lower() if args.mesh else ""
if suffix in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(args.mesh))
elif suffix == ".obj":
    bpy.ops.wm.obj_import(filepath=str(args.mesh))
elif suffix == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(args.mesh))
elif args.mesh:
    sys.exit(f"unsupported mesh format: {suffix}")

imported = list(bpy.data.objects)
meshes = [o for o in imported if o.type == "MESH"]
if not meshes:
    sys.exit("no mesh objects found")

# objects -> fix (rotation fix-up + centering) -> pivot (turntable yaw)
pivot = bpy.data.objects.new("pivot", None)
fix = bpy.data.objects.new("fix", None)
for empty in (pivot, fix):
    bpy.context.scene.collection.objects.link(empty)
fix.rotation_euler = Euler([math.radians(float(v)) for v in args.rot.split(",")])
for obj in imported:
    if obj.parent is None:
        obj.parent = fix
fix.parent = pivot

scene = bpy.context.scene
rigs = [o for o in imported if o.type == "ARMATURE" and o.animation_data]
actions = [a for a in bpy.data.actions if not args.clips or a.name in args.clips] if rigs else []


def clip_frames(action):
    start, end = (int(f) for f in action.frame_range)
    step = int(action.get("step", 1))
    return list(range(start, end + 1, step))


# clip name -> (action or None, frames)
clips = {a.name: (a, clip_frames(a)) for a in actions} or {"static": (None, [scene.frame_start])}


def set_clip(action, frame):
    for r in rigs:
        r.animation_data.action = action
    scene.frame_set(frame)


first_action, first_frames = next(iter(clips.values()))
set_clip(first_action, first_frames[0])


def world_verts():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    chunks = []
    for obj in meshes:
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        m = np.array(obj.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        chunks.append(co)
    return np.concatenate(chunks)


# center on the first frame of the first clip, then fit the camera to every frame of every clip
verts = world_verts()
lo, hi = verts.min(0), verts.max(0)
fix.location = Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
z_lo, z_hi, radius_xy = math.inf, -math.inf, 0.0
for action, frames in clips.values():
    for frame in frames:
        set_clip(action, frame)
        verts = world_verts()
        z_lo, z_hi = min(z_lo, float(verts[:, 2].min())), max(z_hi, float(verts[:, 2].max()))
        radius_xy = max(radius_xy, float(np.sqrt((verts[:, :2] ** 2).sum(1)).max()))
height = z_hi - z_lo

# ---------------------------------------------------------------- toon material
base_rgba = hex_to_linear(args.color)


def toonify(mat, color_attr):
    mat.use_nodes = True
    nt = mat.node_tree
    principled = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")

    # base color: texture link > vertex colors > flat color
    base_link = principled.inputs["Base Color"].links[0].from_socket if principled and principled.inputs["Base Color"].links else None
    if base_link is None and color_attr:
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = color_attr
        base_link = attr.outputs["Color"]
    # vertex colors, whether linked by us or already by the glTF importer
    if base_link is not None and base_link.node.type == "VERTEX_COLOR" and args.vcol_gamma != 1.0:
        gamma = nt.nodes.new("ShaderNodeGamma")
        gamma.inputs["Gamma"].default_value = args.vcol_gamma
        nt.links.new(base_link, gamma.inputs["Color"])
        base_link = gamma.outputs["Color"]
    flat = principled.inputs["Base Color"].default_value[:] if principled and not color_attr else base_rgba

    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    to_rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.45, 0.45, 0.45, 1)   # shadow
    els[1].position, els[1].color = 0.12, (0.75, 0.75, 0.75, 1)  # mid
    lit = els.new(0.45)
    lit.color = (1, 1, 1, 1)                                     # lit
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    color_in = [s for s in mix.inputs if s.type == "RGBA"]
    emission = nt.nodes.new("ShaderNodeEmission")

    nt.links.new(diffuse.outputs[0], to_rgb.inputs[0])
    nt.links.new(to_rgb.outputs["Color"], bw.inputs[0])
    nt.links.new(bw.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], color_in[0])
    if base_link is not None:
        nt.links.new(base_link, color_in[1])
    else:
        color_in[1].default_value = flat
    nt.links.new(next(s for s in mix.outputs if s.type == "RGBA"), emission.inputs["Color"])
    nt.links.new(emission.outputs[0], out.inputs["Surface"])


for obj in meshes:
    attrs = obj.data.color_attributes
    color_attr = (attrs.active_color or attrs[0]).name if len(attrs) else None
    if not obj.data.materials:
        obj.data.materials.append(bpy.data.materials.new(f"{obj.name}_toon"))
    for i, mat in enumerate(obj.data.materials):
        if mat is None:
            mat = obj.data.materials[i] = bpy.data.materials.new(f"{obj.name}_toon")
        toonify(mat, color_attr)

# ---------------------------------------------------------------- camera, light, render settings
elev = math.radians(args.elev)
center = Vector((0, 0, (z_lo + z_hi) / 2))
proj_w = 2 * radius_xy
proj_h = height * math.cos(elev) + 2 * radius_xy * math.sin(elev)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = max(proj_w, proj_h) * args.size / (args.size - 2 * args.pad)
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
view_dir = Vector((0, -math.cos(elev), math.sin(elev)))  # from target towards camera
cam.location = center + view_dir * (height + radius_xy) * 4
cam.rotation_euler = (-view_dir).to_track_quat("-Z", "Y").to_euler()
cam_data.clip_end = (height + radius_xy) * 10
scene.camera = cam

# light comes from the camera's upper-left, so it is the same in every sprite
sun_data = bpy.data.lights.new("sun", "SUN")
sun_data.energy = 3.0
sun_data.use_shadow = args.shadows
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
light_from = (cam.matrix_world.to_3x3() @ Vector((-1.0, 1.2, 1.0))).normalized()
sun.rotation_euler = (-light_from).to_track_quat("-Z", "Y").to_euler()

world = scene.world or bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.eevee.taa_render_samples = 1
scene.render.filter_size = 0.0
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = args.size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"

# ---------------------------------------------------------------- render
raw = args.out / "raw"
raw.mkdir(parents=True, exist_ok=True)
yaws = args.yaws or [round(i * 360 / args.dirs) for i in range(args.dirs)]

for name, (action, frames) in clips.items():
    for yaw in yaws:
        pivot.rotation_euler = (0, 0, math.radians(yaw))
        for i, frame in enumerate(frames):
            set_clip(action, frame)
            scene.render.filepath = str((raw / f"{name}_d{yaw:03d}_f{i:02d}.png").resolve())
            bpy.ops.render.render(write_still=True)

fps = scene.render.fps / scene.render.fps_base
meta = {"source": str(args.mesh or bpy.data.filepath), "size": args.size, "elev": args.elev, "dirs": yaws,
        "clips": {name: {"frames": len(frames), "frame_ms": round(1000 * (frames[1] - frames[0]) / fps) if len(frames) > 1 else 0,
                         "loop": bool(action and action.get("loop"))}
                  for name, (action, frames) in clips.items()}}
(args.out / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"rendered {len(clips)} clips x {len(yaws)} dirs -> {raw}")
