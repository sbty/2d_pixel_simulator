"""Auto-rig a T- or A-pose humanoid mesh and add procedural idle / walk / jump / swing actions, plus one-pose
air_up / air_down / hurt / die actions for side-scrollers.

usage:
  blender -b --factory-startup -P tools/rig_animate.py -- mesh.glb --out out/rigs/name.blend [--rot=X,Y,Z]
          [--weights auto|heat|distance] [--club L|R] [--pickaxe L|R] [--stone L|R] [--no-balance]

The mesh must stand upright in a T- or A-pose facing -Y after --rot (same fix-up values as render_sprites.py).
It is scaled to height 1 with the feet on z=0. Bones are placed from the mesh silhouette (A-pose arms from a line
fit through the arm parts hanging apart from the torso, else T-pose arms at the widest slices; crotch from the gap
between the legs), skinned with bone heat and, if that fails, with
distance weights. Each action keys one distinct pose per rendered sprite and stores "step" (frames between them) and
"loop" custom properties; looping actions do not repeat their first pose at the end.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser(prog="rig_animate.py")
parser.add_argument("mesh", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--rot", default="0,0,0", help="fix-up rotation in degrees X,Y,Z applied after import")
parser.add_argument("--weights", choices=["auto", "heat", "distance"], default="auto")
parser.add_argument("--club", choices=["L", "R"],
                    help="give that hand a club and replace the empty-handed swing with a club smash (\"attack\")")
parser.add_argument("--prop-scale", type=float, default=1.0, help="size factor for the club / pickaxe / stone")
parser.add_argument("--pickaxe", choices=["L", "R"], help="give that hand a pickaxe (held only, keeps the swing)")
parser.add_argument("--stone", choices=["L", "R"],
                    help="give that hand a stone and replace the swing with an overhand throw (\"throw\")")
parser.add_argument("--no-balance", dest="balance", action="store_false",
                    help="keep the mesh's own forward/back lean (default: shear it so the body sits over the feet)")
parser.add_argument("--cape", action="store_true",
                    help="attach an articulated 3-bone cloak + shoulder mantle that billows when falling")
parser.add_argument("--cape-color", default="#b09b7c", help="base sRGB hex color for --cape cloth")
parser.add_argument("--collar-color", default="#917e63", help="base sRGB hex color for --cape shoulder mantle")
parser.add_argument("--merchant-pack", action="store_true",
                    help="attach a strapped leather backpack + bedroll + glowing merchant lantern & belt pouch")
args = parser.parse_args(argv)


def srgb_hex_to_linear(h):
    h = h.lstrip("#")
    vals = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)

# ---------------------------------------------------------------- import, upright, height 1, feet on z=0
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
if args.mesh.suffix.lower() in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(args.mesh))
else:
    bpy.ops.wm.obj_import(filepath=str(args.mesh))

view_layer = bpy.context.view_layer
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
for o in bpy.data.objects:
    o.select_set(o in meshes)
view_layer.objects.active = meshes[0]
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
if len(meshes) > 1:
    bpy.ops.object.join()
body = view_layer.objects.active
body.name = "body"
for o in [o for o in bpy.data.objects if o is not body]:
    bpy.data.objects.remove(o)
fix = Euler([math.radians(float(v)) for v in args.rot.split(",")]).to_matrix().to_4x4()
body.data.transform(fix @ body.matrix_world)
body.matrix_world = Matrix.Identity(4)


def verts_np():
    co = np.empty(len(body.data.vertices) * 3, np.float32)
    body.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


v = verts_np()
lo, hi = v.min(0), v.max(0)
body.data.transform(Matrix.Scale(1 / (hi[2] - lo[2]), 4) @ Matrix.Translation(
    Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))))


def densify(max_len=0.03, rounds=5):
    """split long edges so joints have vertices to bend (low-poly meshes otherwise stretch into webs)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(body.data)
    for _ in range(rounds):
        long_edges = [e for e in bm.edges if e.calc_length() > max_len]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(body.data)
    bm.free()


before = len(body.data.vertices)
densify()
print(f"densify: {before} -> {len(body.data.vertices)} vertices")
v = verts_np()


def surface_samples(n=40000, seed=0):
    """points spread evenly over the surface, so landmarks work for low- and high-poly meshes alike."""
    me = body.data
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    a, b, c = (v[tri.reshape(-1, 3)[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(area), n, p=area / area.sum())
    r1, r2 = rng.random((2, n, 1))
    s = np.sqrt(r1)
    return a[pick] * (1 - s) + b[pick] * s * (1 - r2) + c[pick] * s * r2


pts = surface_samples()
if args.balance:
    # image-to-3D tends to push the body back behind the feet (seen from the side the character leans back);
    # shear forward (-Y) along height so the upper body's surface centroid sits over the feet. Feet stay put at z=0.
    feet = pts[:, 2] < 0.04
    com = pts[pts[:, 2] > 0.3].mean(0)
    k = float(np.clip((com[1] - np.median(pts[feet, 1])) / com[2], -0.4, 0.4))
    print(f"balance: centroid {com[1] - np.median(pts[feet, 1]):+.3f} behind feet at z={com[2]:.2f}, shear {k:+.3f}")
    shear = Matrix(((1, 0, 0, 0), (0, 1, -k, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    body.data.transform(shear)
    pts = pts @ np.array(shear.to_3x3()).T
    v = verts_np()
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

# ---------------------------------------------------------------- landmarks (height = 1)
crotch_z = 0.0
for a in np.arange(0.03, 0.6, 0.01):
    sl = (z >= a) & (z < a + 0.01)
    if sl.sum() > 5 and (np.abs(x[sl]) < 0.015).sum() == 0:
        crotch_z = a + 0.01  # legs are still apart at this height
    elif crotch_z:
        break
min_crotch = 0.14 if args.cape else 0.1
if not min_crotch < crotch_z < (0.45 if args.cape else 0.5):
    print(f"crotch not found ({crotch_z:.2f}), using proportion")
    crotch_z = 0.22 if args.cape else 0.3
hip_z = crotch_z + 0.04
legs = z < crotch_z * 0.6
leg_l = float(np.median(x[legs & (x > 0)]))
leg_r = float(np.median(x[legs & (x < 0)]))
leg_y = float(np.median(y[legs]))

# A-pose: on the front silhouette, an opening (erode + dilate) wipes out limbs thinner than the kernel but keeps
# the torso; what it removed above the hips on each side is the arm, even where the arm touches the body
CELL, KR = 0.01, (11 if args.cape else 9)  # grid cell, opening radius in cells (11 removes thick chibi bracers, 9 default)
gx = np.arange(-0.7, 0.7 + CELL / 2, CELL)
gz = np.arange(0, 1 + CELL / 2, CELL)
occ = np.histogram2d(x, z, (gx, gz))[0] > 0


def box(m, r):
    """sum over a (2r+1)^2 window around each cell."""
    c = np.pad(m.astype(np.int32), (r + 1, r)).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


occ = box(box(occ, 1) > 0, 1) == 9  # close pinholes between samples
torso_mask = box(box(occ, KR) == (2 * KR + 1) ** 2, KR) > 0
soft_torso = box(torso_mask, 2) / 25.0
cx, cz = (gx[:-1] + gx[1:]) / 2, (gz[:-1] + gz[1:]) / 2
loose = occ & ~torso_mask & (cz[None, :] > (0.16 if args.cape else hip_z))


def components(m):
    """4-connected components of a boolean grid, as arrays of (i, j) cells."""
    seen = np.zeros_like(m)
    out = []
    for i0, j0 in zip(*np.nonzero(m)):
        if seen[i0, j0]:
            continue
        stack, cells_ = [(i0, j0)], []
        seen[i0, j0] = True
        while stack:
            i, j = stack.pop()
            cells_.append((i, j))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a_, b_ = i + di, j + dj
                if 0 <= a_ < m.shape[0] and 0 <= b_ < m.shape[1] and m[a_, b_] and not seen[a_, b_]:
                    seen[a_, b_] = True
                    stack.append((a_, b_))
        out.append(np.array(cells_))
    return out


ARM = {}
min_cells = 14 if args.cape else 30
min_arm_len = 0.10 if args.cape else 0.15
comps = [c for c in components(loose) if len(c) >= min_cells]
for side, s in (("L", 1), ("R", -1)):
    fits = []
    for c in comps:
        if s * cx[c[:, 0]].mean() <= 0.05:
            continue
        q = np.stack([cx[c[:, 0]], cz[c[:, 1]]], 1)
        m = q.mean(0)
        d = np.linalg.svd(q - m)[2][0]
        d *= -np.sign(d[1]) if abs(d[1]) > 0.5 else s * np.sign(d[0])  # hanging arms point down, flat ones outward
        if s * d[0] > -0.05:  # arms run out from the shoulder; big ears hanging inward-down are not arms
            fits.append((c, q, m, d))
    if not fits:
        continue
    c, q, m, d = max(fits, key=lambda f: (s * f[1][:, 0]).max())  # the part reaching furthest out
    t = (q - m) @ d
    start, end = m + d * (t.min() - 0.02), m + d * t.max()
    rel = q - start
    perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
    sel = (np.abs(x - start[0]) < 0.2) & (np.abs(z - (start[1] + end[1]) / 2) < 0.3) & (s * x > 0)
    ARM[side] = dict(start=start, end=end, d=d, r=float(np.percentile(perp, 90)) + CELL / 2,
                     length=float(t.max() - t.min()), y=float(np.median(y[sel])) if sel.any() else 0.0)
if args.cape and len(ARM) == 1:
    found_side = next(iter(ARM))
    miss_side = "R" if found_side == "L" else "L"
    fa = ARM[found_side]
    if fa["length"] >= min_arm_len and fa["d"][1] < -0.26:
        ARM[miss_side] = dict(
            start=np.array([-fa["start"][0], fa["start"][1]]),
            end=np.array([-fa["end"][0], fa["end"][1]]),
            d=np.array([-fa["d"][0], fa["d"][1]]),
            r=fa["r"], length=fa["length"], y=fa["y"],
        )
        print(f"mirrored {found_side} A-pose arm to {miss_side}")
apose = len(ARM) == 2 and all(ARM[s]["length"] >= min_arm_len for s in "LR")
if ARM:
    print("arm fit: " + " ".join(f"{k} len={a['length']:.2f} d={np.round(a['d'], 2)}" for k, a in ARM.items()))
# hanging 15+ degrees below horizontal; flatter arms go through the T-pose path below
apose = apose and all(ARM[s]["d"][1] < -0.26 for s in "LR")
if apose:
    arm_z = float(np.mean([ARM[s]["start"][1] for s in "LR"]))
    band = (z > arm_z - 0.14) & (z < arm_z - 0.07)
else:
    # T-pose: the arms are at the height of the widest slices
    bins = np.linspace(0, 1, 61)
    widths = np.array([np.ptp(x[(z >= a) & (z < b)]) if ((z >= a) & (z < b)).sum() > 5 else 0
                       for a, b in zip(bins[:-1], bins[1:])])
    centers = (bins[:-1] + bins[1:]) / 2
    arm_z = float(centers[widths > 0.75 * widths.max()].mean())
    band = (z > arm_z - 0.14) & (z < arm_z - 0.07)
    shoulder_x = float(np.percentile(np.abs(x[band]), 95))
    arm_sel = (np.abs(x) > shoulder_x * 1.3) & (np.abs(z - arm_z) < 0.06)
    arm_y = float(np.median(y[arm_sel])) if arm_sel.any() else 0.0
    for side, hand in (("L", float(x.max())), ("R", float(x.min()))):
        s = math.copysign(1, hand)
        ARM[side] = dict(start=np.array([s * shoulder_x * 0.8, arm_z]), end=np.array([hand, arm_z]), y=arm_y)
neck_z = min(arm_z + 0.05, 0.85)
chest_z = arm_z - 0.06
body_y = float(np.median(y[band]))
print(f"landmarks: {'A' if apose else 'T'}-pose arm_z={arm_z:.3f} crotch_z={crotch_z:.3f} "
      f"legs_x=({leg_r:.3f},{leg_l:.3f}) arms: " + " ".join(
          f"{s} {np.round(ARM[s]['start'], 3)}->{np.round(ARM[s]['end'], 3)}" for s in "LR"))

torso_pts = (z > hip_z) & (z < neck_z) & (np.abs(x) < 0.24)
back_y = float(np.percentile(y[torso_pts], 95)) if torso_pts.any() else body_y + 0.12
front_y = float(np.percentile(y[torso_pts], 12)) if torso_pts.any() else body_y - 0.12
sh_pts = (z > chest_z) & (z < neck_z + 0.03)
sh_half_w = float(np.clip(np.percentile(np.abs(x[sh_pts]), 86) if sh_pts.any() else 0.18, 0.14, 0.26))
cape_top_z = min(neck_z - 0.01, 0.72)
cape_bot_z = 0.13
cape_len = max(0.22, cape_top_z - cape_bot_z)

# ---------------------------------------------------------------- armature
arm_data = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", arm_data)
bpy.context.scene.collection.objects.link(rig)
for o in bpy.data.objects:
    o.select_set(False)
view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")


def bone(name, head, tail, parent=None, deform=True):
    b = arm_data.edit_bones.new(name)
    b.head, b.tail = Vector(head), Vector(tail)
    b.parent = arm_data.edit_bones[parent] if parent else None
    b.use_deform = deform
    return b


mid_spine = (hip_z + chest_z) / 2
bone("root", (0, body_y, 0), (0, body_y, 0.08), deform=False)
bone("hips", (0, body_y, hip_z), (0, body_y, mid_spine), "root")
bone("spine", (0, body_y, mid_spine), (0, body_y, chest_z), "hips")
bone("chest", (0, body_y, chest_z), (0, body_y, neck_z), "spine")
bone("head", (0, body_y, neck_z), (0, body_y, 1.0), "chest")
for side, a in ARM.items():
    def along(f):
        px, pz = a["start"] + (a["end"] - a["start"]) * f
        return (px, a["y"], pz)
    bone(f"upper_arm.{side}", along(0), along(0.48), "chest")
    bone(f"forearm.{side}", along(0.48), along(0.85), f"upper_arm.{side}")
    bone(f"hand.{side}", along(0.85), along(1), f"forearm.{side}")
for side, lx in (("L", leg_l), ("R", leg_r)):
    knee = hip_z * 0.5
    bone(f"thigh.{side}", (lx, leg_y, hip_z), (lx, leg_y, knee), "hips")
    bone(f"shin.{side}", (lx, leg_y, knee), (lx, leg_y, 0.05), f"thigh.{side}")
    bone(f"foot.{side}", (lx, leg_y, 0.05), (lx, leg_y - 0.08, 0.015), f"shin.{side}")
if args.cape:
    c_y0 = back_y + 0.008
    p0 = (0.0, c_y0, cape_top_z)
    p1 = (0.0, c_y0 + 0.015, cape_top_z - cape_len * 0.32)
    p2 = (0.0, c_y0 + 0.030, cape_top_z - cape_len * 0.66)
    p3 = (0.0, c_y0 + 0.045, cape_bot_z)
    bone("cape_1", p0, p1, "chest")
    bone("cape_2", p1, p2, "cape_1")
    bone("cape_3", p2, p3, "cape_2")
bpy.ops.object.mode_set(mode="OBJECT")

# ---------------------------------------------------------------- skinning


def unweighted_ratio():
    return sum(1 for vt in body.data.vertices if not any(g.weight > 1e-4 for g in vt.groups)) / len(body.data.vertices)


def point_segment_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def smoothstep(e0, e1, t):
    s = np.clip((t - e0) / (e1 - e0), 0, 1)
    return s * s * (3 - 2 * s)


def distance_weights():
    """split every vertex between body regions (soft at the shoulders and hips so joints bend instead of
    stretching), then share each region's part among that region's bones by inverse distance."""
    body.vertex_groups.clear()
    x, z = v[:, 0], v[:, 2]
    side_arm = {}
    for j, (side, s) in enumerate((("L", 1), ("R", -1))):
        if apose:
            # near the arm axis and outside the opened torso silhouette
            a = ARM[side]
            rel = v[:, [0, 2]] - a["start"]
            perp = np.abs(rel[:, 0] * a["d"][1] - rel[:, 1] * a["d"][0])
            gi = np.clip(np.searchsorted(gx, x) - 1, 0, len(cx) - 1)
            gj = np.clip(np.searchsorted(gz, z) - 1, 0, len(cz) - 1)
            side_arm[side] = (smoothstep(0.7, 0.2, soft_torso[gi, gj]) * smoothstep(-0.03, 0.02, rel @ a["d"])
                              * smoothstep(a["r"] * 1.9, a["r"] * 1.3, perp) * (s * x > 0))
        else:
            # outside the torso silhouette, between the hips and a bit above the arm line
            # (the upper limit keeps wide helmets / horns / hair on the head)
            side_arm[side] = (smoothstep(shoulder_x * 0.85, shoulder_x * 1.25, np.abs(x))
                              * smoothstep(hip_z, hip_z + 0.06, z) * smoothstep(arm_z + 0.14, arm_z + 0.08, z)
                              * (s * x > 0))
    arm = side_arm["L"] + side_arm["R"]
    leg = smoothstep(hip_z + 0.05, hip_z - 0.07, z) * (1 - arm)
    torso = 1 - arm - leg
    left = x > 0
    regions = {
        ("hips", "spine", "chest", "head"): torso,
        ("upper_arm.L", "forearm.L", "hand.L"): side_arm["L"],
        ("upper_arm.R", "forearm.R", "hand.R"): side_arm["R"],
        ("thigh.L", "shin.L", "foot.L"): leg * left,
        ("thigh.R", "shin.R", "foot.R"): leg * ~left,
    }
    for names, share in regions.items():
        d = np.stack([point_segment_dist(v, np.array(arm_data.bones[n].head_local),
                                         np.array(arm_data.bones[n].tail_local)) for n in names], 1)
        w = 1 / (d + 5e-3) ** 4
        w = w / w.sum(1, keepdims=True) * share[:, None]
        for j, n in enumerate(names):
            group = body.vertex_groups.new(name=n)
            for i in np.nonzero(w[:, j] > 1e-3)[0]:
                group.add([int(i)], float(w[i, j]), "REPLACE")
    if not body.modifiers.get("Armature"):
        mod = body.modifiers.new("Armature", "ARMATURE")
        mod.object = rig
    body.parent = rig


if args.cape:
    for n in ("cape_1", "cape_2", "cape_3"):
        arm_data.bones[n].use_deform = False
if args.weights in ("auto", "heat"):
    for o in bpy.data.objects:
        o.select_set(o in (body, rig))
    view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    ratio = unweighted_ratio()
    print(f"bone heat: {ratio:.1%} vertices unweighted")
    if ratio > 0.01 and args.weights == "auto":
        print("falling back to distance weights")
        distance_weights()
else:
    distance_weights()
if args.cape:
    for n in ("cape_1", "cape_2", "cape_3"):
        arm_data.bones[n].use_deform = True

# ---------------------------------------------------------------- posing helpers
REST = {b.name: (b.matrix_local.to_3x3(), (b.tail_local - b.head_local).normalized()) for b in arm_data.bones}
ORDER = []


def walk_tree(b):
    ORDER.append(b.name)
    for c in b.children:
        walk_tree(c)


walk_tree(arm_data.bones["root"])
LEN = {n: (arm_data.bones[n].tail_local - arm_data.bones[n].head_local).length for n in REST}
prev_q = {}


def rad(d):
    return math.radians(d)


def leg_dir(deg):
    """down, tilted forward (-Y) by deg."""
    return Vector((0, -math.sin(rad(deg)), -math.cos(rad(deg))))


def arm_dir(side, fwd, out=12.0):
    """hanging down, swung forward by fwd degrees and spread outward by out degrees."""
    s = 1 if side == "L" else -1
    return Vector((s * math.sin(rad(out)), -math.sin(rad(fwd)) * math.cos(rad(out)), -math.cos(rad(fwd)) * math.cos(rad(out))))


def cape_aim(d1, d2, d3, side_deg=0.0):
    if not args.cape:
        return {}
    out = {}
    for name, deg, k in (("cape_1", d1, 0.4), ("cape_2", d2, 0.75), ("cape_3", d3, 1.0)):
        sx = -math.sin(rad(side_deg * k))
        cx_ = math.cos(rad(side_deg * k))
        out[name] = Vector((sx, math.sin(rad(deg)) * cx_, -math.cos(rad(deg)) * cx_))
    return out


def crouch_drop(thigh_deg, shin_deg):
    """how far the hips must drop so the feet stay on the floor for these leg angles."""
    lt, ls = LEN["thigh.L"], LEN["shin.L"]
    return lt + ls - lt * math.cos(rad(thigh_deg)) - ls * math.cos(rad(shin_deg))


def twist(deg):
    return Quaternion((0, 0, 1), rad(deg))


def lean(deg):
    """positive = lean forward."""
    return Quaternion((1, 0, 0), rad(deg))


def key(frame, aim=None, rot=None, loc=None):
    """aim: bone -> absolute direction, rot: bone -> extra rotation on top of the parent, loc: bone -> offset."""
    aim, rot, loc = aim or {}, rot or {}, loc or {}
    absolute = {}
    for name in ORDER:
        pb = rig.pose.bones[name]
        parent_abs = absolute[pb.parent.name] if pb.parent else Quaternion()
        m, rest_dir = REST[name]
        if name in aim:
            r_abs = rest_dir.rotation_difference(aim[name].normalized())
        elif name in rot:
            r_abs = rot[name] @ parent_abs
        else:
            r_abs = parent_abs
        absolute[name] = r_abs
        q = (m.inverted() @ (parent_abs.inverted() @ r_abs).to_matrix() @ m).to_quaternion()
        if name in prev_q and q.dot(prev_q[name]) < 0:
            q.negate()
        prev_q[name] = q
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = q
        pb.location = m.inverted() @ Vector(loc.get(name, (0, 0, 0)))
        pb.keyframe_insert("rotation_quaternion", frame=frame, group=name)
        pb.keyframe_insert("location", frame=frame, group=name)


def arms(fwd_l, fwd_r, out=12.0, bend=20.0):
    return {"upper_arm.L": arm_dir("L", fwd_l, out), "forearm.L": arm_dir("L", fwd_l + bend, out),
            "upper_arm.R": arm_dir("R", fwd_r, out), "forearm.R": arm_dir("R", fwd_r + bend, out)}


def legs_pose(thigh_l, shin_l, thigh_r, shin_r):
    return {"thigh.L": leg_dir(thigh_l), "shin.L": leg_dir(shin_l),
            "thigh.R": leg_dir(thigh_r), "shin.R": leg_dir(shin_r)}


def new_action(name, frames, step, loop):
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    act.use_frame_range = True
    act.frame_start, act.frame_end = 0, (frames - 1) * step
    act["step"], act["loop"] = step, loop
    rig.animation_data_create()
    rig.animation_data.action = act
    prev_q.clear()
    return act


# ---------------------------------------------------------------- actions
def idle(n=8, step=3):
    new_action("idle", n, step, True)
    for i in range(n):
        b = math.sin(2 * math.pi * i / n)
        if args.cape:
            aim = {**arms(10 + 3 * b, 24 + 3 * b, out=10 + 2 * b, bend=28),
                   **cape_aim(8 + 2 * b, 12 + 3 * b, 15 + 3 * b, side_deg=6)}
        else:
            aim = arms(4 + 3 * b, 4 + 3 * b, out=12 + 2 * b)
        if args.merchant_pack:
            c = math.cos(2 * math.pi * i / n)
            key(i * step, aim=aim,
                rot={"chest": twist(2.0 * c) @ lean(-3.2 * b)},
                loc={"hips": (0, 0, -0.018 * (1 - b) * 0.5)})
        else:
            key(i * step, aim=aim,
                rot={"chest": lean(-1.5 * b)}, loc={"hips": (0, 0, -0.006 * (1 - b) / 2)})


def walk(n=8, step=3):
    new_action("walk", n, step, True)
    for i in range(n):
        p = 2 * math.pi * i / n
        swing = 34 * math.sin(p)
        bend_l = 50 * max(0.0, math.cos(p))   # knee bends while the leg travels forward
        bend_r = 50 * max(0.0, -math.cos(p))
        if args.cape:
            wave = math.sin(2 * p - 0.7)
            c_aim = cape_aim(15 + 4 * wave, 22 + 5 * math.sin(2 * p - 1.3), 28 + 6 * math.sin(2 * p - 1.9), side_deg=10)
            arm_p = arms(-20 * math.sin(p), 24 + 18 * math.sin(p), bend=26)
        else:
            c_aim = {}
            arm_p = arms(-22 * math.sin(p), 22 * math.sin(p))
        aim = {**arm_p, **legs_pose(swing, swing - bend_l, -swing, -swing - bend_r), **c_aim}
        drop = 0.02 * (1 - abs(math.cos(p)))  # lowest when both feet are down
        key(i * step, aim=aim, rot={"hips": twist(6 * math.sin(p)), "chest": twist(-8 * math.sin(p))},
            loc={"hips": (0, 0, -drop)})


def jump(step=3):
    # (thigh, shin, hips extra drop, root height, chest lean, arm swing)
    poses = [
        (0, 0, 0, 0, 0, 5, (12, 18, 24)),
        (40, -30, 0, 0, 15, -35, (24, 34, 46)),
        (55, -45, 0, 0, 22, -50, (32, 46, 60)),
        (-5, -5, 0, 0.06, -5, 150, (22, 30, 38)),
        (35, -40, 0, 0.20, 0, 120, (28, 40, 52)),
        (40, -45, 0, 0.26, 5, 100, (48, 68, 86)),
        (10, 0, 0, 0.18, 5, 80, (82, 106, 124)),
        (40, -30, 0, 0, 18, 30, (44, 60, 76)),
        (15, -10, 0, 0, 6, 10, (24, 32, 42)),
        (0, 0, 0, 0, 0, 5, (12, 18, 24)),
    ]
    new_action("jump", len(poses), step, False)
    for i, (th, sh, extra, up, ln, arm, cp) in enumerate(poses):
        on_ground = up == 0
        drop = (crouch_drop(th, sh) if on_ground else 0) + extra
        key(i * step, aim={**arms(arm, arm, out=20), **legs_pose(th, sh, th, sh), **cape_aim(*cp, side_deg=14)},
            rot={"chest": lean(ln)}, loc={"root": (0, 0, up), "hips": (0, 0, -drop)})


def swing(step=2):
    if args.cape:
        poses = [
            (0, 0, arms(14, 22, out=10, bend=24), (10, 15, 20)),
            (-10, -8, {"upper_arm.R": arm_dir("R", 112, 5), "forearm.R": arm_dir("R", 138, 4),
                       "upper_arm.L": arm_dir("L", 85, 14), "forearm.L": arm_dir("L", 115, 10)}, (14, 22, 30)),
            (-14, -10, {"upper_arm.R": arm_dir("R", 122, 5), "forearm.R": arm_dir("R", 148, 4),
                        "upper_arm.L": arm_dir("L", 95, 14), "forearm.L": arm_dir("L", 125, 10)}, (16, 24, 32)),
            (10, 10, {"upper_arm.R": arm_dir("R", 74, 4), "forearm.R": arm_dir("R", 58, 3),
                      "upper_arm.L": arm_dir("L", 56, 14), "forearm.L": arm_dir("L", 52, 10)}, (32, 46, 60)),
            (18, 20, {"upper_arm.R": arm_dir("R", 38, 4), "forearm.R": arm_dir("R", 6, 3),
                      "upper_arm.L": arm_dir("L", 28, 14), "forearm.L": arm_dir("L", 12, 10)}, (46, 64, 80)),
            (18, 20, {"upper_arm.R": arm_dir("R", 28, 4), "forearm.R": arm_dir("R", -4, 3),
                      "upper_arm.L": arm_dir("L", 20, 14), "forearm.L": arm_dir("L", 6, 10)}, (40, 56, 70)),
            (8, 8, {"upper_arm.R": arm_dir("R", 26, 7), "forearm.R": arm_dir("R", 36, 5),
                    "upper_arm.L": arm_dir("L", 18, 14), "forearm.L": arm_dir("L", 32, 12)}, (22, 32, 42)),
            (0, 0, arms(14, 22, out=10, bend=24), (10, 15, 20)),
        ]
        new_action("swing", len(poses), step, False)
        stance = legs_pose(16, 6, -10, -10)
        drop = max(crouch_drop(16, 6), crouch_drop(10, 10))
        for i, (tw, ln, arm_aim, cp) in enumerate(poses):
            extra = 0.015 * ln / 22
            key(i * step, aim={**arm_aim, **stance, **cape_aim(*cp, side_deg=12)},
                rot={"spine": twist(tw * 0.4), "chest": twist(tw * 0.6) @ lean(ln)},
                loc={"hips": (0, 0, -drop - extra)})
        return
    # overhead two-handed chop with empty hands: (chest twist, chest lean, R upper/fore arm, L upper/fore arm)
    up_back = Vector((-0.25, 0.45, 0.85))
    poses = [
        (0, 0, arms(35, 35, out=8)),
        (-25, -8, {"upper_arm.R": Vector((-0.35, 0.3, 0.88)), "forearm.R": Vector((-0.2, 0.6, 0.75)),
                   "upper_arm.L": Vector((0.1, 0.2, 0.95)), "forearm.L": Vector((-0.2, 0.5, 0.8))}),
        (-35, -12, {"upper_arm.R": up_back, "forearm.R": Vector((-0.1, 0.8, 0.5)),
                    "upper_arm.L": Vector((0.05, 0.35, 0.92)), "forearm.L": Vector((-0.25, 0.7, 0.6))}),
        (-5, 5, {"upper_arm.R": Vector((-0.15, -0.55, 0.8)), "forearm.R": Vector((-0.05, -0.75, 0.6)),
                 "upper_arm.L": Vector((0.1, -0.5, 0.85)), "forearm.L": Vector((-0.1, -0.75, 0.6))}),
        (15, 20, {"upper_arm.R": Vector((0.0, -0.9, -0.2)), "forearm.R": Vector((0.1, -0.85, -0.45)),
                  "upper_arm.L": Vector((0.15, -0.9, -0.2)), "forearm.L": Vector((0.0, -0.85, -0.45))}),
        (22, 28, {"upper_arm.R": Vector((0.15, -0.55, -0.8)), "forearm.R": Vector((0.3, -0.45, -0.85)),
                  "upper_arm.L": Vector((0.3, -0.55, -0.75)), "forearm.L": Vector((0.2, -0.45, -0.85))}),
        (10, 12, arms(30, 30, out=10)),
        (0, 0, arms(35, 35, out=8)),
    ]
    new_action("swing", len(poses), step, False)
    stance = legs_pose(18, 8, -12, -12)
    drop = max(crouch_drop(18, 8), crouch_drop(12, 12))
    for i, (tw, ln, arm_aim) in enumerate(poses):
        extra = 0.02 * ln / 28  # sink a little into the strike
        key(i * step, aim={**arm_aim, **stance}, rot={"spine": twist(tw * 0.4), "chest": twist(tw * 0.6) @ lean(ln)},
            loc={"hips": (0, 0, -drop - extra)})


def material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    return mat


def hold(obj, side, tilt, back=0.0):
    """parent obj to the hand bone. Its local +Z points forward, tilted up by tilt degrees off the forearm, and
    local +Y is +Z turned 90 degrees further forward (in the side-view plane); its origin goes to the middle of
    the hand, moved back by `back` along +Z."""
    hb = arm_data.bones[f"hand.{side}"]
    grip = (hb.head_local + hb.tail_local) / 2
    f = (hb.tail_local - hb.head_local).normalized()
    fwd = Vector((0, -1, 0))
    fwd = (fwd - f * fwd.dot(f)).normalized()
    axis = (fwd * math.cos(rad(tilt)) - f * math.sin(rad(tilt))).normalized()
    ahead = Vector((1, 0, 0)).cross(axis).normalized()
    rot = Matrix((ahead.cross(axis), ahead, axis)).transposed().to_4x4()  # columns: local X, Y, Z
    obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", f"hand.{side}"
    view_layer.update()
    obj.matrix_world = Matrix.Translation(grip - axis * back) @ rot


def prop_object(name, bm, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_club(side, length=0.38):
    """a tapered wooden club gripped in the hand, sticking out forward and a bit up; parented to the hand bone."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.016, radius2=0.042, depth=length,
                          matrix=Matrix.Translation((0, 0, length / 2)))
    club = prop_object("club", bm, [material("club_wood", (0.34, 0.18, 0.07))])
    hold(club, side, 20, back=0.05)  # 0.05 sticks out behind the fist


def add_pickaxe(side, length=0.42):
    """a pickaxe held near the end of the handle, pointing up and forward, with the iron head across the top."""
    import bmesh
    bm = bmesh.new()
    r_shaft = 0.022 if args.cape else 0.014
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r_shaft, radius2=r_shaft, depth=length,
                          matrix=Matrix.Translation((0, 0, length / 2)))
    n = len(bm.faces)
    for s in (1, -1):  # two tapered prongs, front one a little longer, curving down at the tips
        tip = (0.20 if s == 1 else 0.15) if args.cape else (0.17 if s == 1 else 0.13)
        r1 = 0.040 if args.cape else 0.026
        r2 = 0.012 if args.cape else 0.006
        bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r1, radius2=r2, depth=tip,
                              matrix=Matrix.Translation((0, s * tip / 2, length - 0.03))
                              @ Matrix.Rotation(rad(-102 * s), 4, "X"))
    for fc in list(bm.faces)[n:]:
        fc.material_index = 1
    wood_c = (0.48, 0.26, 0.11) if args.cape else (0.34, 0.18, 0.07)
    iron_c = (0.62, 0.78, 0.98) if args.cape else (0.45, 0.47, 0.52)
    pick = prop_object("pickaxe", bm, [material("pick_wood", wood_c), material("pick_iron", iron_c)])
    hold(pick, side, 26 if args.cape else 65, back=0.04)


def add_cape_mesh():
    """build an articulated 3D traveler cloak + shoulder mantle weighted to chest and cape_1..3."""
    import bmesh
    nu, nv = 15, 19
    bm = bmesh.new()
    c_y0 = back_y + 0.008
    grid_outer, grid_inner, v_weights = [], [], []

    def seg_weights(v_frac):
        if v_frac < 0.08:
            t = v_frac / 0.08
            return {"chest": 1.0 - 0.7 * t, "cape_1": 0.7 * t}
        if v_frac < 0.36:
            s = smoothstep(0.4, 1.0, (v_frac - 0.08) / 0.28)
            return {"cape_1": 1.0 - 0.5 * s, "cape_2": 0.5 * s}
        if v_frac < 0.68:
            t = (v_frac - 0.36) / 0.32
            w1 = 0.5 * (1.0 - smoothstep(0.0, 0.4, t))
            w3 = 0.5 * smoothstep(0.55, 1.0, t)
            return {"cape_1": w1, "cape_2": 1.0 - w1 - w3, "cape_3": w3}
        w2 = 0.5 * (1.0 - smoothstep(0.0, 0.45, (v_frac - 0.68) / 0.32))
        return {"cape_2": w2, "cape_3": 1.0 - w2}

    for j in range(nv):
        vf = j / (nv - 1)
        zc = cape_top_z - cape_len * vf
        base_y = c_y0 + 0.045 * vf
        half_w = sh_half_w * (0.96 + 0.38 * vf)
        wrap = 0.095 * (1.0 - 0.3 * vf)
        thick = 0.044 + 0.010 * vf
        row_o, row_i = [], []
        w_dict = seg_weights(vf)
        for i in range(nu):
            uf = (i / (nu - 1)) * 2.0 - 1.0
            xc = uf * half_w
            pleat = 0.018 * vf * math.cos(uf * math.pi * 2.5)
            arch = -wrap * (uf ** 2)
            z_hem = zc - 0.022 * vf * (1.0 - uf ** 2)
            row_o.append(bm.verts.new((xc, base_y + arch + pleat + thick * 0.5, z_hem)))
            row_i.append(bm.verts.new((xc, base_y + arch + pleat - thick * 0.5, z_hem)))
            v_weights.extend((w_dict, w_dict))
        grid_outer.append(row_o)
        grid_inner.append(row_i)

    for j in range(nv - 1):
        for i in range(nu - 1):
            bm.faces.new((grid_outer[j][i], grid_outer[j + 1][i], grid_outer[j + 1][i + 1], grid_outer[j][i + 1])).material_index = 0
            bm.faces.new((grid_inner[j][i], grid_inner[j][i + 1], grid_inner[j + 1][i + 1], grid_inner[j + 1][i])).material_index = 0
    for i in range(nu - 1):
        bm.faces.new((grid_outer[0][i], grid_outer[0][i + 1], grid_inner[0][i + 1], grid_inner[0][i])).material_index = 1
        bm.faces.new((grid_inner[-1][i], grid_inner[-1][i + 1], grid_outer[-1][i + 1], grid_outer[-1][i])).material_index = 0
    for j in range(nv - 1):
        bm.faces.new((grid_inner[j][0], grid_outer[j][0], grid_outer[j + 1][0], grid_inner[j + 1][0])).material_index = 0
        bm.faces.new((grid_outer[j][-1], grid_inner[j][-1], grid_inner[j + 1][-1], grid_outer[j + 1][-1])).material_index = 0

    n_ring = 16
    mid_y = (back_y + front_y) * 0.5
    rad_y = max(0.075, (back_y - front_y) * 0.48)
    ring_top_o, ring_top_i, ring_bot_o, ring_bot_i = [], [], [], []
    for k in range(n_ring):
        ang = (-0.82 + 1.64 * k / (n_ring - 1)) * math.pi
        sx = math.sin(ang) * (sh_half_w * 1.04)
        sy = mid_y + math.cos(ang) * rad_y
        nx_out, ny_out = math.sin(ang) * 0.026, math.cos(ang) * 0.026
        z_hi = cape_top_z + 0.024 - 0.015 * (1.0 - math.cos(ang))
        z_lo = cape_top_z - 0.055 - 0.025 * abs(math.sin(ang))
        ring_top_o.append(bm.verts.new((sx + nx_out, sy + ny_out, z_hi)))
        ring_top_i.append(bm.verts.new((sx, sy, z_hi)))
        ring_bot_o.append(bm.verts.new((sx * 1.05 + nx_out, sy + ny_out, z_lo)))
        ring_bot_i.append(bm.verts.new((sx * 1.02, sy, z_lo)))
        v_weights.extend(({"chest": 0.85, "cape_1": 0.15},) * 4)

    for k in range(n_ring - 1):
        for quad in (
            (ring_top_o[k], ring_bot_o[k], ring_bot_o[k + 1], ring_top_o[k + 1]),
            (ring_top_i[k], ring_top_i[k + 1], ring_bot_i[k + 1], ring_bot_i[k]),
            (ring_top_i[k], ring_top_o[k], ring_top_o[k + 1], ring_top_i[k + 1]),
            (ring_bot_o[k], ring_bot_i[k], ring_bot_i[k + 1], ring_bot_o[k + 1]),
        ):
            bm.faces.new(quad).material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cape_obj = prop_object("cape", bm, [
        material("cape_cloth", srgb_hex_to_linear(args.cape_color)),
        material("cape_collar", srgb_hex_to_linear(args.collar_color)),
    ])
    groups = {n: cape_obj.vertex_groups.new(name=n) for n in ("chest", "cape_1", "cape_2", "cape_3")}
    for idx, wd in enumerate(v_weights):
        for bname, w in wd.items():
            if w > 1e-4:
                groups[bname].add([idx], float(w), "REPLACE")
    mod = cape_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    cape_obj.parent = rig


def add_stone(side, r=0.05):
    """a lumpy grey-brown stone in the hand."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r)
    rng = np.random.default_rng(3)
    for vt in bm.verts:
        vt.co *= 0.8 + 0.35 * rng.random()
    stone = prop_object("stone", bm, [material("stone", (0.30, 0.26, 0.21))])
    hold(stone, side, 30, back=-r * 0.6)


def club_attack(side, step=2):
    # one-handed overhead smash with the club hand: (chest twist, chest lean, upper arm fwd, forearm fwd)
    # fwd is degrees swung forward from hanging down: 180 = straight up, beyond that behind the head
    s = 1 if side == "L" else -1
    other = "R" if side == "L" else "L"
    poses = [
        (0, 0, 25, 80),
        (12 * s, -8, 150, 205),
        (25 * s, -12, 165, 235),
        (0, 5, 140, 150),
        (-15 * s, 22, 70, 60),
        (-18 * s, 26, 45, 30),
        (-5 * s, 10, 30, 70),
        (0, 0, 25, 80),
    ]
    new_action("attack", len(poses), step, False)
    stance = legs_pose(18, 8, -12, -12) if side == "L" else legs_pose(-12, -12, 18, 8)
    drop = max(crouch_drop(18, 8), crouch_drop(12, 12))
    for i, (tw, ln, up, fore) in enumerate(poses):
        aim = {f"upper_arm.{side}": arm_dir(side, up, 8), f"forearm.{side}": arm_dir(side, fore, 8),
               f"upper_arm.{other}": arm_dir(other, 15 - ln * 0.5, 18), f"forearm.{other}": arm_dir(other, 35 - ln * 0.5, 18)}
        extra = 0.02 * max(ln, 0) / 26  # sink a little into the strike
        key(i * step, aim={**aim, **stance}, rot={"spine": twist(tw * 0.4), "chest": twist(tw * 0.6) @ lean(ln)},
            loc={"hips": (0, 0, -drop - extra)})


def throw(side, step=2):
    # overhand throw with the stone hand: (chest twist, chest lean, upper arm fwd, forearm fwd, other arm fwd)
    s = 1 if side == "L" else -1
    other = "R" if side == "L" else "L"
    poses = [
        (0, 0, 10, 40, 10),
        (20 * s, -10, -50, 200, 55),   # wind-up: hand behind the shoulder
        (-18 * s, 16, 95, 85, -30),    # release: arm straight out front
        (-10 * s, 10, 50, 60, -10),
    ]
    new_action("throw", len(poses), step, False)
    stance = legs_pose(18, 8, -12, -12) if side == "L" else legs_pose(-12, -12, 18, 8)
    drop = max(crouch_drop(18, 8), crouch_drop(12, 12))
    for i, (tw, ln, up, fore, oth) in enumerate(poses):
        aim = {f"upper_arm.{side}": arm_dir(side, up, 10), f"forearm.{side}": arm_dir(side, fore, 10),
               f"upper_arm.{other}": arm_dir(other, oth, 20), f"forearm.{other}": arm_dir(other, oth + 25, 20)}
        key(i * step, aim={**aim, **stance}, rot={"spine": twist(tw * 0.4), "chest": twist(tw * 0.6) @ lean(ln)},
            loc={"hips": (0, 0, -drop)})


def single_poses():
    """one-pose actions for side-scroller states: rising (legs tucked), falling (legs reaching down), hurt, dead."""
    new_action("air_up", 1, 1, False)
    if args.cape:
        key(0, aim={**arms(50, 50, out=18), **legs_pose(68, -15, 58, -25), **cape_aim(22, 32, 42, side_deg=14)},
            rot={"chest": lean(8)})
    else:
        key(0, aim={**arms(55, 55, out=20), **legs_pose(70, -15, 60, -25)}, rot={"chest": lean(8)})
    new_action("air_down", 1, 1, False)
    if args.cape:
        key(0, aim={**arms(125, 125, out=24), **legs_pose(10, 4, -8, -8), **cape_aim(104, 128, 146, side_deg=22)},
            rot={"chest": lean(-4)})
    else:
        key(0, aim={**arms(140, 140, out=30), **legs_pose(10, 4, -8, -8)}, rot={"chest": lean(-4)})
    new_action("hurt", 1, 1, False)
    drop = max(crouch_drop(14, 2), crouch_drop(10, 10))
    if args.cape:
        key(0, aim={**arms(35, 20, out=28), **legs_pose(14, 2, -10, -10), **cape_aim(72, 96, 114, side_deg=18)},
            rot={"spine": lean(-8), "chest": lean(-16)}, loc={"hips": (0, 0.02, -drop)})
    else:
        key(0, aim={**arms(35, 20, out=30), **legs_pose(14, 2, -10, -10)},
            rot={"spine": lean(-8), "chest": lean(-18)}, loc={"hips": (0, 0.02, -drop)})
    new_action("die", 1, 1, False)
    key(0, aim={**arms(80, 65, out=35), **legs_pose(25, 5, 12, 0), **cape_aim(45, 62, 75, side_deg=16)},
        rot={"root": lean(-30), "chest": lean(-10)})


def add_merchant_props():
    """strapped leather travel backpack + tan bedroll on the back, glowing brass lantern + coin pouch in front."""
    import bmesh

    def em_material(name, hex_col, emission=0.0):
        mat = material(name, srgb_hex_to_linear(hex_col))
        if emission > 0:
            bsdf = mat.node_tree.nodes["Principled BSDF"]
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*srgb_hex_to_linear(hex_col), 1.0)
                bsdf.inputs["Emission Strength"].default_value = emission
        return mat

    def add_box(bm, center, size, mat_idx=0, rot_euler=(0.0, 0.0, 0.0)):
        before = set(bm.faces)
        bmesh.ops.create_cube(bm, size=1.0)
        new_faces = [f for f in bm.faces if f not in before]
        new_verts = list({vt for f in new_faces for vt in f.verts})
        mat = (Matrix.Translation(center)
               @ Euler(rot_euler).to_matrix().to_4x4()
               @ Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
        bmesh.ops.transform(bm, matrix=mat, verts=new_verts)
        for f in new_faces:
            f.material_index = mat_idx

    def add_cyl(bm, center, r1, r2, depth, mat_idx=0, segs=10, rot_euler=(0.0, 0.0, 0.0)):
        before = set(bm.faces)
        mat = Matrix.Translation(center) @ Euler(rot_euler).to_matrix().to_4x4()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=depth, matrix=mat)
        for f in bm.faces:
            if f not in before:
                f.material_index = mat_idx

    def add_sphere(bm, center, scale_xyz, mat_idx=0, subdiv=2):
        before = set(bm.faces)
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        new_faces = [f for f in bm.faces if f not in before]
        new_verts = list({vt for f in new_faces for vt in f.verts})
        mat = Matrix.Translation(center) @ Matrix.Diagonal((*scale_xyz, 1.0))
        bmesh.ops.transform(bm, matrix=mat, verts=new_verts)
        for f in new_faces:
            f.material_index = mat_idx

    def parent_chest(obj):
        view_layer.update()
        mw = obj.matrix_world.copy()
        obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", "chest"
        view_layer.update()
        obj.matrix_world = mw

    torso_m = (z > 0.24) & (z < 0.62) & (np.abs(x) < 0.24)
    m_back_y = float(np.percentile(y[torso_m], 92)) if torso_m.any() else back_y
    m_front_y = float(np.percentile(y[torso_m], 10)) if torso_m.any() else front_y

    bm_pack = bmesh.new()
    add_sphere(bm_pack, (0.0, m_back_y + 0.12, 0.43), (0.17, 0.145, 0.185), mat_idx=0)
    add_box(bm_pack, (0.0, m_back_y + 0.12, 0.49), (0.31, 0.25, 0.08), mat_idx=1, rot_euler=(0.12, 0, 0))
    add_cyl(bm_pack, (0.0, m_back_y + 0.11, 0.635), 0.078, 0.078, 0.34, mat_idx=2, segs=10,
            rot_euler=(0.0, math.radians(90), 0.0))
    for sx in (-0.09, 0.09):
        add_box(bm_pack, (sx, m_back_y + 0.13, 0.52), (0.04, 0.27, 0.26), mat_idx=3)
    bmesh.ops.recalc_face_normals(bm_pack, faces=bm_pack.faces)
    parent_chest(prop_object("merchant_pack", bm_pack, [
        em_material("pack_leather", "#6e4023"),
        em_material("pack_flap", "#945a33"),
        em_material("pack_bedroll", "#cfa06b"),
        em_material("pack_brass", "#d9a234"),
    ]))

    bm_front = bmesh.new()
    lx, ly, lz = -0.14, m_front_y - 0.115, 0.35
    add_cyl(bm_front, (lx, ly, lz + 0.095), 0.075, 0.025, 0.055, mat_idx=0, segs=8)
    add_cyl(bm_front, (lx, ly, lz), 0.058, 0.048, 0.13, mat_idx=1, segs=8)
    add_cyl(bm_front, (lx, ly, lz - 0.075), 0.055, 0.062, 0.035, mat_idx=0, segs=8)
    add_sphere(bm_front, (-0.17, m_front_y - 0.01, 0.25), (0.055, 0.055, 0.065), mat_idx=2)
    bmesh.ops.recalc_face_normals(bm_front, faces=bm_front.faces)
    parent_chest(prop_object("merchant_lantern", bm_front, [
        em_material("lantern_brass", "#6e4e1e"),
        em_material("lantern_glow", "#fff29c", emission=1.2),
        em_material("belt_pouch", "#d9a234"),
    ]))


if args.cape:
    add_cape_mesh()
if args.merchant_pack:
    add_merchant_props()
for side, add in ((args.club, add_club), (args.pickaxe, add_pickaxe), (args.stone, add_stone)):
    if side:
        add(side)
        prop = bpy.data.objects[add.__name__[4:]]
        prop.scale = prop.scale * args.prop_scale
idle()
walk()
jump()
if args.club:
    club_attack(args.club)
elif args.stone:
    throw(args.stone)
else:
    swing()
single_poses()
rig.animation_data.action = bpy.data.actions["idle"]
bpy.context.scene.render.fps = 24
args.out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
print(f"saved {args.out} with actions: {', '.join(a.name for a in bpy.data.actions)}")
