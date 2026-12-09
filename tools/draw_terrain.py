"""Draw 16x16 terrain tile sets, liquid animations and terrain debris as pixel art (procedural, seeded).

usage: python draw_terrain.py --out out/game [--seed 1]

Per material (dirt, sand, rock, moss_rock) writes terrain_<material>.png, 128x128 = 8x8 tiles of 16x16:
  0-15  center fills            16-23 top edge (air above)    24-31 bottom edge (air below)
  32-39 left edge (air left)    40-47 right edge (air right)
  48-55 outer corners, 2 each: TL TL TR TR BL BL BR BR  (air on both named sides, rounded)
  56-59 inner corners: TL TR BL BR (solid tile whose only air neighbour is that diagonal)
  60-63 freshly broken faces (just dug / blasted)
Air pixels are transparent. Edge contours meet their neighbours 2px in at the tile border, so any top tile joins
any other top tile, a top tile joins an outer corner, and so on; in between they wander 0-6px deep in steps of up to
2px, with 2-4px bumps or dents, 1px bites and 2x2 chips. Outer corners are rounded with a chipped 4-6px radius.
Look (docs/ART_DIRECTION.md): dark cave colours, an 8-step ramp per material whose dark end turns blue-violet.
Texture = soft 4px / 2px lumps (value noise whose lattice on the tile border is 0.5 in every tile, so it is
continuous across any seam) + 1px grain, made stronger where the lumps flatten out so the border shows neither a jump
nor a calm band; rock adds flat irregular patches one ramp step lighter or darker, spread evenly (wrapped).
Edges have no light rim: solid pixels near air fade towards the material's darkest colour (most below, least
above); only the top surface gets one faint lighter step, and moss puts a brighter pixel every few px on top.
Also writes liquid_{water,oil,smoke}.png (4 frames of 16x16, loop; semi-transparent and grainy),
terrain_debris.png (8x8 x 32: one row per material, small irregular chunks down to 2px grains), a .json for each
sheet, the *_preview.png files and terrain_preview.png (a small cave built from every set, x3), all on #0b0a10.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ops import hex_rgb

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()

T = 16
YY, XX = np.mgrid[0:T, 0:T]
BG = (11, 10, 16, 255)  # the game's cave background


def pal(*hexes):
    return np.array([hex_rgb(h) for h in hexes], np.uint8)


# ramp: 8 shades, darkest (blue-violet) .. lightest. fill: share of each shade in a plain fill (light ones rare);
# fresh: share in a just-broken face. grain: weight of the 1px noise against the soft lumps (dirt clumpy, sand fine
# and even in a narrow band of its ramp); patches: rock gets flat irregular +-1 step patches on top.
MATS = {
    "dirt": dict(ramp=pal("#140d13", "#1f1318", "#2c1a1b", "#3b231f", "#4b2d24", "#5d392b", "#714735", "#875a42"),
                 fill=[.01, .05, .15, .32, .30, .12, .04, .01], patches=False, grain=.3,
                 pebble=pal("#1d1a22", "#2f2b33", "#45404a"), root=pal("#1a1012", "#2a1c18")),
    "sand": dict(ramp=pal("#2a1d1a", "#3e2b20", "#55402a", "#6e5533", "#87693d", "#9c7c48", "#b08f56", "#c4a46a"),
                 fill=[.02, .10, .36, .40, .11, .01, 0, 0], patches=False, grain=.2),
    "rock": dict(ramp=pal("#0e0d14", "#15151d", "#1c1e27", "#252832", "#2f333e", "#3a3f4b", "#474d5a", "#575e6c"),
                 fill=[.01, .04, .16, .38, .30, .09, .02, 0], patches=True, grain=.12),
}
MATS["moss_rock"] = dict(MATS["rock"], moss=pal("#101a16", "#16261b", "#1f3520", "#2b4625", "#3a582b", "#4c6c33",
                                                "#6a8c3e"))
FRESH = [0, 0, .03, .12, .27, .30, .20, .08]

GRID = 4  # value-noise lattice cells per tile (4px apart)


# ---------------------------------------------------------------- texture
def lump_noise(rng, cells=GRID, shared=True):
    """value noise that wraps around the tile; with shared=True its lattice row 0 / column 0 (the tile border) is
    0.5 in every tile, so tiles join seamlessly whatever their neighbours are and no pattern repeats every 16px."""
    g = rng.random((cells, cells))
    if shared:
        g[0, :] = g[:, 0] = 0.5
    f = np.arange(T) * cells / T
    i0 = np.floor(f).astype(int)
    t = f - i0
    t = t * t * (3 - 2 * t)
    i1 = (i0 + 1) % cells
    a = g[i0][:, i0] * (1 - t)[None, :] + g[i0][:, i1] * t[None, :]
    b = g[i1][:, i0] * (1 - t)[None, :] + g[i1][:, i1] * t[None, :]
    return a * (1 - t)[:, None] + b * t[:, None]


def lumps(rng):
    return 0.4 * lump_noise(rng) + 0.6 * lump_noise(rng, 2 * GRID) - 0.5


_r = np.random.default_rng(0)
LUMP_SD = np.std([lumps(_r) for _ in range(600)], axis=0)  # per-pixel spread of the lumps (0 on the border)
GRAIN_SD = math.sqrt(1 / 12)


BORDER = np.minimum(np.minimum(XX, T - 1 - XX), np.minimum(YY, T - 1 - YY))  # px from the tile border


def patches(idx, rng, sizes=(1.8, 2.8, 3.8)):
    """irregular flat patches, each only one ramp step lighter or darker, in 3 sizes, centred anywhere and wrapped
    around the tile (not kept to the middle, which would line them up on a 16px grid). A patch cut by the border
    only makes a 1-step change there, and that is dithered out over the 2 border rows, so no seam shows."""
    for r in rng.choice(sizes, int(rng.integers(3, 6))):
        cx, cy = rng.uniform(0, T), rng.uniform(0, T)
        dx = (XX + .5 - cx + T / 2) % T - T / 2
        dy = (YY + .5 - cy + T / 2) % T - T / 2
        m = np.hypot(dx, dy) < r + 0.9 * (rng.random((T, T)) - 0.5)
        m &= (BORDER > 1) | (rng.random((T, T)) < 0.3 * BORDER)  # dithered out on the 2 border rows
        idx[m] = np.clip(idx[m] + rng.choice([-1, 1]), 0, 7)


def shade_index(field, fractions):
    """rank the field and cut it into ramp indices with the given shares (every tile gets the same histogram)."""
    order = field.ravel().argsort().argsort() / field.size
    return np.searchsorted(np.cumsum(fractions)[:-1], order, side="right").reshape(field.shape)


def walk(rng, x, y, n, dirs=((0, 1), (1, 0), (0, -1), (-1, 0))):
    pts = []
    for _ in range(n):
        pts.append((y, x))
        dy, dx = dirs[rng.integers(len(dirs))]
        x, y = int(np.clip(x + dx, 0, T - 1)), int(np.clip(y + dy, 0, T - 1))
    return pts


def crack(idx, rng, n=None, amount=3):
    """thin, meandering dark seam (darker by `amount` steps), mostly diagonal-down."""
    x, y = int(rng.integers(2, 14)), int(rng.integers(1, 10))
    dx = int(rng.choice([-1, 1]))
    for _ in range(rng.integers(4, 9) if n is None else n):
        idx[y, x] = max(0, idx[y, x] - amount)
        if rng.random() < 0.5:
            x = int(np.clip(x + dx, 0, T - 1))
        else:
            y += 1
        if y >= T:
            break


def texture(name, rng, fresh=False):
    """-> (H, W, 3) colours. Ramp indices from soft lumps + 1px grain, then small per-material details."""
    m = MATS[name]
    ramp = m["ramp"]
    g = m["grain"] + (0.1 if fresh else 0)
    # the lumps flatten out at the tile border (shared lattice value 0.5, so they are continuous across any seam);
    # extra grain there keeps the local contrast the same, so neither a jump nor a calm band shows at the border
    amp = np.sqrt(np.maximum(g * g + 0.6 * (1 - g) ** 2 * (LUMP_SD.max() ** 2 - LUMP_SD ** 2) / GRAIN_SD ** 2, 0))
    field = (1 - g) * lumps(rng) + amp * (rng.random((T, T)) - 0.5)
    idx = shade_index(field, FRESH if fresh else m["fill"])
    if m["patches"] and not fresh:
        patches(idx, rng)
    if name in ("rock", "moss_rock"):
        if fresh:
            crack(idx, rng, amount=2)
        fleck = rng.random((T, T)) < 0.005  # rare light mineral flecks
        idx[fleck] = np.minimum(idx[fleck] + 3, 7)
    if name == "sand":  # sparse single light grains, very few dark ones
        idx[rng.random((T, T)) < 0.01] = 2
        idx[rng.random((T, T)) < 0.015] = 7
    if fresh:  # short light fracture facets with a dark underside
        for _ in range(2):
            x0, y0 = rng.integers(2, 14, 2)
            ang = rng.choice([0.4, 0.9, 2.2, 2.7])
            for k in range(rng.integers(3, 6)):
                x, y = int(round(x0 + k * math.cos(ang))), int(round(y0 + k * math.sin(ang)))
                if 0 <= x < T and 0 <= y < T:
                    idx[y, x] = 7
                    if y + 1 < T:
                        idx[y + 1, x] = max(idx[y + 1, x] - 2, 1)
    img = ramp[idx].copy()
    if name == "dirt" and not fresh:
        for _ in range(rng.poisson(0.8)):  # small pebbles, 1-4px, lit top-left
            pts = walk(rng, int(rng.integers(1, 15)), int(rng.integers(1, 15)), int(rng.integers(1, 5)))
            top = min(pts)
            for p in pts:
                img[p] = m["pebble"][2 if p == top else 1 if rng.random() < 0.6 else 0]
        if rng.random() < 0.15:
            root(img, rng, name)
    if name == "moss_rock" and not fresh and rng.random() < 0.3:
        moss_patch(img, rng, rng.integers(3, 13), rng.integers(3, 13))
    return img


def root(img, rng, name, x=None, y0=None, length=None):
    """1px thin root, wandering down."""
    r = MATS[name]["root"]
    x = int(rng.integers(2, 14)) if x is None else x
    y = int(rng.integers(1, 6)) if y0 is None else y0
    for k in range(int(rng.integers(5, 10)) if length is None else length):
        if not (0 <= y < T):
            break
        img[y, x] = r[1] if k % 3 else r[0]
        y += 1
        if rng.random() < 0.3:
            x = int(np.clip(x + rng.choice([-1, 1]), 0, T - 1))


def moss_patch(img, rng, cx, cy):
    """small irregular clump of moss, lighter on its upper pixels."""
    mo = MATS["moss_rock"]["moss"]
    pts = walk(rng, int(cx), int(cy), int(rng.integers(4, 9)))
    top = min(p[0] for p in pts)
    for y, x in pts:
        img[y, x] = mo[3] if y == top else mo[int(rng.integers(1, 3))]


# ---------------------------------------------------------------- edges
def contour(rng, base=2, lo=0, hi=6):
    """depth of air along an edge; 2px at both ends so neighbouring edge tiles meet. In between it wanders 0-6px
    with steps of up to 2px (so it can leave the border depth quickly instead of pinching towards it) and gets one
    or two 2-4px wide bumps or dents."""
    d = np.full(T, base)
    for i in range(1, T - 1):
        d[i] = np.clip(d[i - 1] + rng.choice([-2, -1, 0, 0, 1, 2]), lo, hi)
    for _ in range(int(rng.integers(1, 3))):
        c, w = int(rng.integers(3, 11)), int(rng.integers(2, 5))
        d[c:c + w] = np.clip(d[c:c + w] + rng.choice([-3, -2, 2, 3]), lo, hi)
    for i in range(T - 2, 0, -1):  # walk back so the far end also lands on base
        d[i] = min(d[i], d[i + 1] + 2) if d[i] > d[i + 1] else max(d[i], d[i + 1] - 2)
    d[-1] = d[0] = base
    for i in range(1, T - 1):  # no 1px-wide peak or pit (they read as hairs / grass)
        if (d[i] - d[i - 1]) * (d[i] - d[i + 1]) > 0:
            d[i] = d[i - 1] if abs(d[i] - d[i - 1]) < abs(d[i] - d[i + 1]) else d[i + 1]
    return d


def air_top(rng):
    return YY < contour(rng)[None, :]


def air_left(rng):
    return XX < contour(rng)[:, None]


def air_outer_tl(rng):
    """both edges plus a rounded corner of 4-6px radius whose arc is chipped (1-2px bites along it)."""
    rad = rng.uniform(4.5, 6.0)
    c = 2 + rad  # arc tangent to the 2px border depth on both sides
    air = air_top(rng) | air_left(rng)
    ang = np.arctan2(YY + 0.5 - c, XX + 0.5 - c)
    r = rad + 0.7 * np.sin(4 * ang + rng.random() * 6.3) - 1.2 * (rng.random((T, T)) < 0.18)
    return air | ((XX < c) & (YY < c) & (np.hypot(XX + 0.5 - c, YY + 0.5 - c) > r))


def air_inner_tl(rng):
    return np.hypot(XX + 0.5, YY + 0.5) < 2.0 + 1.0 * rng.random((T, T))


def roughen(air, rng):
    """1px bites out of the surface and one 2x2 chip per tile; 1px spikes are then thinned out."""
    solid = ~air
    pad = np.pad(air, 1)
    touch = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]) & solid
    inner = np.zeros_like(air)
    inner[1:-1, 1:-1] = True
    ys, xs = np.nonzero(touch & inner)
    if len(ys) and rng.random() < 0.6:
        k = rng.integers(len(ys))
        air[ys[k]:ys[k] + 2, xs[k]:xs[k] + 2] |= inner[ys[k]:ys[k] + 2, xs[k]:xs[k] + 2]
    air = air | (touch & inner & (rng.random((T, T)) < 0.06))
    return despike(air, rng)


def despike(air, rng, keep=2):
    """solid pixels with air on both sides (1px spikes / hairs): keep at most `keep` per tile (one per ~8px)."""
    solid = ~air
    pad = np.pad(air, 1)
    spike = solid & ((pad[1:-1, :-2] & pad[1:-1, 2:]) | (pad[:-2, 1:-1] & pad[2:, 1:-1]))
    ys, xs = np.nonzero(spike)
    for k in rng.permutation(len(ys))[keep:]:
        air[ys[k], xs[k]] = True
    return air


def distance_to_air(air, n=3):
    """1..n for solid pixels within n steps (4-neighbour) of air in this tile, 0 elsewhere."""
    d = np.zeros(air.shape, int)
    front = air.copy()
    for k in range(1, n + 1):
        pad = np.pad(front, 1)
        grow = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]) & ~front
        d[grow & (d == 0) & ~air] = k
        front |= grow
    return d


def light(img, air, name):
    """no rim: solid pixels fade towards the darkest ramp colour near air (most below, least above); only the top
    surface gets one faint lighter step. Returns the exposure masks (air above / below / left / right)."""
    ramp = MATS[name]["ramp"].astype(np.float32)
    solid = ~air
    pad = np.pad(air, 1, constant_values=False)
    up, down = pad[:-2, 1:-1] & solid, pad[2:, 1:-1] & solid
    left, right = pad[1:-1, :-2] & solid, pad[1:-1, 2:] & solid
    dist = distance_to_air(air)
    fade = np.select([dist == 1, dist == 2, dist == 3], [0.42, 0.22, 0.09], 0.0)
    top = up & ~down & ~left & ~right  # a flat top surface; arcs and steps fade like walls
    fade[top] = 0.0
    fade[down] = 0.55
    out = img.astype(np.float32)
    out = out * (1 - fade[..., None]) + ramp[0] * fade[..., None]
    out[top] = out[top] * 0.78 + ramp[6] * 0.22
    up2 = np.pad(top, ((1, 0), (0, 0)))[:-1] & solid & ~up & (dist == 2)
    out[up2] = img[up2]  # the row under the lit surface is not darkened either
    img[:] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return up, down, left, right


def edge_details(img, air, name, kind, rng, rims):
    up, down, left, right = rims
    m = MATS[name]
    ramp = m["ramp"]
    if name == "sand" and kind in ("top", "outer"):  # sand slumps: 1-2 soft ledges, 3-6px wide, 1px high
        lip = np.pad(up, ((0, 1), (0, 0)))[1:] & air
        for _ in range(int(rng.integers(1, 3))):
            x0, w = int(rng.integers(1, T - 4)), int(rng.integers(3, 7))
            for x in range(x0, min(x0 + w, T - 1)):
                ys = np.nonzero(lip[:, x])[0]
                if len(ys):
                    img[ys[0], x] = ramp[4]
                    air[ys[0], x] = False
    if name == "dirt" and kind == "bottom":  # thin roots hanging into the air
        for x in rng.choice(np.arange(2, T - 2), 2, replace=False):
            ys = np.nonzero(~air[:, x])[0]
            if len(ys):
                n = int(rng.integers(2, 5))
                root(img, rng, name, x=int(x), y0=int(ys.max()) - 1, length=n + 1)
                air[ys.max():ys.max() + n, x] = False
                img[min(ys.max() + n, T) - 1, x] = m["root"][0]
    if name in ("rock", "moss_rock") and kind == "bottom":  # a small tapering drip of stone
        x = int(rng.integers(3, T - 4))
        ys = np.nonzero(~air[:, x])[0]
        if len(ys):
            y = int(ys.max()) + 1
            for k, w in enumerate((2, 1)[:int(rng.integers(1, 3))]):
                if y + k < T:
                    img[y + k, x:x + w] = ramp[1]
                    air[y + k, x:x + w] = False
    if name == "moss_rock":
        mo = m["moss"]
        if kind in ("top", "outer"):  # moss carpet on the upper surface, a few blades standing up
            first = np.argmax(~air, axis=0)
            for x in range(T):
                if air[:, x].all() or not up[first[x], x]:
                    continue
                n = 1 + (rng.random() < 0.6) + (rng.random() < 0.3)
                for k in range(n):
                    y = first[x] + k
                    if y < T and not air[y, x]:
                        img[y, x] = mo[4 - k] if k < 2 else mo[1]
                if first[x] > 0 and rng.random() < 0.25:
                    img[first[x] - 1, x] = mo[3]
                    air[first[x] - 1, x] = False
                if (x + int(rng.integers(0, 2))) % 3 == 0:  # a brighter moss pixel every few px
                    img[first[x], x] = mo[6]
        elif kind == "bottom":  # a few strands hanging down
            for x in rng.choice(np.arange(1, T - 1), 3, replace=False):
                ys = np.nonzero(~air[:, x])[0]
                if len(ys):
                    y = ys.max() + 1
                    for k in range(int(rng.integers(1, 4))):
                        if y + k < T:
                            img[y + k, x] = mo[2] if k else mo[1]
                            air[y + k, x] = False
        elif kind in ("left", "right") and rng.random() < 0.6:  # sparse tufts on the upper wall
            for y in rng.choice(np.arange(1, 8), 2, replace=False):
                xs = np.nonzero(left[y] | right[y])[0]
                if len(xs):
                    img[y, xs[0]] = mo[3]


def tile(name, kind, rng, flip=(False, False), fresh=False):
    img = texture(name, rng, fresh)
    if kind == "center" or kind == "broken":
        air = np.zeros((T, T), bool)
    else:
        base = {"top": air_top, "bottom": air_top, "left": air_left, "right": air_left,
                "outer": air_outer_tl, "inner": air_inner_tl}[kind](rng)
        if kind == "bottom":
            base = base[::-1]
        if kind == "right":
            base = base[:, ::-1]
        if flip[0]:
            base = base[:, ::-1]
        if flip[1]:
            base = base[::-1]
        air = roughen(base, rng)
        rims = light(img, air, name)
        detail_kind = "outer" if kind == "outer" and not flip[1] else ("bottom" if kind == "outer" else kind)
        edge_details(img, air, name, detail_kind, rng, rims)
    rgba = np.zeros((T, T, 4), np.uint8)
    rgba[..., :3] = img
    rgba[..., 3] = np.where(air, 0, 255)
    return rgba


CORNERS = [("TL", (False, False)), ("TR", (True, False)), ("BL", (False, True)), ("BR", (True, True))]


def tileset(name, rng):
    tiles = [(f"center_{i}", tile(name, "center", rng)) for i in range(16)]
    for kind in ("top", "bottom", "left", "right"):
        tiles += [(f"{kind}_{i}", tile(name, kind, rng)) for i in range(8)]
    for c, fl in CORNERS:
        tiles += [(f"outer_{c}_{i}", tile(name, "outer", rng, fl)) for i in range(2)]
    tiles += [(f"inner_{c}", tile(name, "inner", rng, fl)) for c, fl in CORNERS]
    tiles += [(f"broken_{i}", tile(name, "broken", rng, fresh=True)) for i in range(4)]
    assert len(tiles) == 64
    return tiles


def save_sheet(name, cells, cell, cols, preview=4):
    w, h = cell
    rows = -(-len(cells) // cols)
    out = Image.new("RGBA", (w * cols, h * rows))
    rects = {}
    for k, (label, im) in enumerate(cells):
        x, y = (k % cols) * w, (k // cols) * h
        out.paste(Image.fromarray(im), (x, y))
        rects[label] = {"x": x, "y": y, "w": w, "h": h, "index": k}
    out.save(args.out / f"{name}.png")
    (args.out / f"{name}.json").write_text(json.dumps({"image": f"{name}.png", "cell": {"w": w, "h": h},
                                                       "frames": rects}, indent=2))
    bg = Image.new("RGBA", out.size, BG)
    bg.alpha_composite(out)
    bg.resize((out.width * preview, out.height * preview), Image.NEAREST).save(args.out / f"{name}_preview.png")
    print(f"{name}: {len(cells)} x {w}x{h} -> {out.width}x{out.height}")
    return out


# ---------------------------------------------------------------- liquids (4-frame loops)
RIPPLE = {k: np.random.default_rng(s).choice([-0.4, 0, 0, 0.4], T) for k, s in (("water", 11), ("oil", 12),
                                                                                ("smoke", 13))}


def liquid(kind):
    """semi-transparent, grainy. Every moving part travels a multiple of 4px per frame on a 16px period -> loops."""
    rng = np.random.default_rng({"water": 3, "oil": 4, "smoke": 7}[kind])
    grain = rng.random((T, T))  # static 1px grain, scrolled with the body
    low = 0.6 * lump_noise(rng, 4, shared=False) + 0.4 * lump_noise(rng, 8, shared=False)
    frames = []
    for f in range(4):
        im = np.zeros((T, T, 4), np.uint8)
        if kind == "smoke":  # drifts up 4px per frame, thin and patchy
            field = np.roll(0.7 * low + 0.3 * grain, -4 * f, axis=0)
            cols = pal("#46434c", "#58555c", "#6c686e", "#827d82")
            alpha = np.array([34, 60, 86, 112])
            lv = np.digitize(field, [0.42, 0.52, 0.62, 0.72]) - 1
            for k in range(4):
                im[lv == k] = (*cols[k], alpha[k])
        else:
            water = kind == "water"
            body = pal("#22508e", "#285c9c", "#3068aa", "#3a76b8") if water else pal("#0b0806", "#120d09",
                                                                                     "#19120c", "#211810")
            a_body = np.array([182, 174, 166, 160]) if water else np.array([205, 200, 196, 192])
            surf_c = pal("#5aa0d8", "#9fd4f4") if water else pal("#2a2418", "#7c6c3e")
            # two waves (periods 16px / 8px, phases looping in 4 / 2 frames) + a fixed 1px ripple: less regular
            wave = (0.9 * np.sin(2 * math.pi * XX[0] / T + f * math.pi / 2)
                    + 0.55 * np.sin(4 * math.pi * XX[0] / T + 1.3 - f * math.pi) + RIPPLE[kind])
            surf = 2 + np.round(wave).astype(int)
            for x in range(T):  # no 1px needles: a lone higher / lower column takes its neighbour's height
                l, r = surf[(x - 1) % T], surf[(x + 1) % T]
                if (surf[x] - l) * (surf[x] - r) > 0:
                    surf[x] = l
            field = np.roll(0.55 * low + 0.45 * grain, 4 * f, axis=1)  # current drifting right
            lv = np.clip(np.digitize(field, [0.38, 0.5, 0.64]), 0, 3)
            for x in range(T):
                s = surf[x]
                depth = np.arange(T) - s
                lvx = np.clip(lv[:, x] - (depth > 8), 0, 3)  # deeper is a step darker
                for y in range(s + 1, T):
                    im[y, x] = (*body[lvx[y]], a_body[lvx[y]])
                if water:
                    im[s, x] = (*surf_c[1 if (x + 4 * f) % 5 else 0], 205)
                else:  # glossy amber / olive crest line
                    im[s, x] = (*(surf_c[1] if (x + 4 * f) % 4 else pal("#9a8a56")[0]), 235)
                if s + 1 < T:
                    im[s + 1, x] = (*surf_c[0], 175 if water else 215)
                if not water and s + 3 < T and (x + 4 * f) % 16 < 9:  # faint violet-green sheen band
                    im[s + 3, x, :3] = pal("#2a2238" if (x + 4 * f) % 16 < 5 else "#1f2a1c")[0]
            for gx, gy in ((3, 7), (11, 11), (7, 14)):  # glints drifting right 4px per frame
                x = (gx + 4 * f) % T
                if water:
                    im[gy, x] = (*surf_c[0], 190)
                    im[gy, (x + 1) % T] = (*surf_c[1], 150)
                else:  # sparse specular pixels drifting with the current
                    im[gy, x] = (*pal("#8a7a50")[0], 230)
                    im[gy, (x + 1) % T] = (*pal("#6a5a3a")[0], 215)
        frames.append((f"{kind}_{f}", im))
    return frames


# ---------------------------------------------------------------- debris (8x8)
SIZES = [11, 8, 6, 5, 4, 3, 2, 2]  # pixels per chunk: a few chunks, the rest grains


def debris(name, rng):
    m = MATS[name]
    ramp = m["ramp"]
    out = []
    for k, n in enumerate(SIZES):
        im = np.zeros((8, 8, 4), np.uint8)
        pts = {(3 + int(rng.integers(0, 2)), 3 + int(rng.integers(0, 2)))}
        while len(pts) < n:  # compact growth: free neighbours touching more of the chunk are likelier
            cand = {(y + dy, x + dx) for y, x in pts for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0))} - pts
            cand = sorted(c for c in cand if 1 <= c[0] <= 6 and 1 <= c[1] <= 6)
            w = np.array([sum((y + dy, x + dx) in pts for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)))
                          for y, x in cand], float) ** 4
            pts.add(cand[rng.choice(len(cand), p=w / w.sum())])
        pts = sorted(pts)
        for y, x in pts:
            lit = (y - 1, x) not in pts or (y, x - 1) not in pts
            dark = (y + 1, x) not in pts or (y, x + 1) not in pts
            c = 5 if n > 2 else 6  # flying bits read a little lighter than the wall
            c = c + 2 if lit and not dark else c - 2 if dark and not lit else c + int(rng.integers(-1, 1))
            col = ramp[min(c, 7)].astype(float)
            if name in ("rock", "moss_rock"):  # grey chunks would vanish against the rock: lift them
                col = col * 1.55 + 14
            im[y, x] = (*np.clip(col, 0, 255).astype(np.uint8), 255)
        if name == "moss_rock" and k % 2 == 0:
            y, x = pts[0]
            im[y, x] = (*m["moss"][4], 255)
        out.append((f"{name}_{k}", im))
    return out


# ---------------------------------------------------------------- preview cave
CAVE = ["####################",
        "####################",
        "#####.......########",
        "####..........######",
        "###.............####",
        "###..####.......####",
        "###..#####......####",
        "####.######....#####",
        "####..####.....#####",
        "#####.........######",
        "######.....#########",
        "####################"]


def pick(tiles, cave, x, y, rng):
    names = [n for n, _ in tiles]

    def air(dx, dy):
        yy, xx = y + dy, x + dx
        return 0 <= yy < len(cave) and 0 <= xx < len(cave[0]) and cave[yy][xx] == "."
    u, d, l, r = air(0, -1), air(0, 1), air(-1, 0), air(1, 0)
    if u and l:
        key = "outer_TL"
    elif u and r:
        key = "outer_TR"
    elif d and l:
        key = "outer_BL"
    elif d and r:
        key = "outer_BR"
    elif u:
        key = "top"
    elif d:
        key = "bottom"
    elif l:
        key = "left"
    elif r:
        key = "right"
    elif air(-1, -1):
        key = "inner_TL"
    elif air(1, -1):
        key = "inner_TR"
    elif air(-1, 1):
        key = "inner_BL"
    elif air(1, 1):
        key = "inner_BR"
    else:
        key = "center"
    choices = [i for i, n in enumerate(names) if n == key or n.startswith(key + "_")]
    return tiles[int(rng.choice(choices))][1]


args.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)
scenes = []
for name in MATS:
    tiles = tileset(name, rng)
    save_sheet(f"terrain_{name}", tiles, (T, T), 8)
    scene = np.zeros((len(CAVE) * T, len(CAVE[0]) * T, 4), np.uint8)
    prng = np.random.default_rng(5)
    for y, row in enumerate(CAVE):
        for x, c in enumerate(row):
            if c == "#":
                scene[y * T:(y + 1) * T, x * T:(x + 1) * T] = pick(tiles, CAVE, x, y, prng)
    scenes.append(scene)

for kind in ("water", "oil", "smoke"):
    save_sheet(f"liquid_{kind}", liquid(kind), (T, T), 4, preview=8)
save_sheet("terrain_debris", [c for name in MATS for c in debris(name, rng)], (8, 8), 8, preview=8)

grid = Image.new("RGBA", (scenes[0].shape[1] * 2 + T, scenes[0].shape[0] * 2 + T), BG)
for k, sc in enumerate(scenes):
    im = Image.fromarray(sc)
    grid.alpha_composite(im, ((k % 2) * (im.width + T), (k // 2) * (im.height + T)))
grid.resize((grid.width * 3, grid.height * 3), Image.NEAREST).save(args.out / "terrain_preview.png")
print("terrain_preview.png: dirt, sand / rock, moss_rock caves")
