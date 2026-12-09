"""Draw the small projectile / effect sprite sheets directly as pixel art (no 3D: at 8-16px it adds nothing).

usage: python draw_effects.py --out out/game [--preview-scale 8]

Writes stone_projectile.png (4 x 8x8), gun_projectile.png (3 x 8x8) and world_effects.png (13 x 16x16 on a 4x4
grid), each with a .json of frame rects and a *_preview.png on the game's #0b0a10 background. Projectiles fly to the
right. Look (docs/ART_DIRECTION.md): no black outlines. Hot things are a heat field mapped through one fire ramp,
white / yellow core -> orange -> red -> a low-alpha (30-90) glow -> clear, with a 1-3px halo from a blurred copy of
the field; smoke and liquids are semi-transparent and grainy; explosions, digging and splashes are mostly 1px
particles scattered from a seeded generator; sparks are a compact 2x2 white core with short rays; everything stays
inside a 1px margin of its cell. Solid things (the stone) use a hue-shifted ramp and the coloured
selective outline from pixel_ops.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ops import hex_rgb, selective_outline

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--preview-scale", type=int, default=8)
args = parser.parse_args()

BG = (11, 10, 16, 255)  # the game's cave background
# heat thresholds, hottest first: (min heat, colour, alpha)
FIRE = [(.90, "#fffbea", 255), (.76, "#fff09c", 255), (.62, "#ffd043", 255), (.49, "#ff9d2c", 255),
        (.37, "#f2621f", 255), (.27, "#c63619", 230), (.19, "#8c2215", 160), (.12, "#e2561d", 88),
        (.07, "#c43c19", 56), (.035, "#9a2c16", 32)]
SMOKE = [(.72, "#8c868a", 150), (.52, "#6e696e", 122), (.34, "#555158", 94), (.2, "#403d44", 64),
         (.09, "#322f36", 34)]


def ramp_map(field, ramp):
    """float field -> RGBA through a (threshold, hex, alpha) ramp; below the last threshold stays clear."""
    im = np.zeros(field.shape + (4,), np.uint8)
    done = np.zeros(field.shape, bool)
    for thr, col, a in ramp:
        m = (field >= thr) & ~done
        im[m] = (*hex_rgb(col), a)
        done |= m
    return im


def over(top, bottom):
    """alpha-composite two RGBA uint8 arrays (top over bottom)."""
    ta, ba = top[..., 3:] / 255.0, bottom[..., 3:] / 255.0
    a = ta + ba * (1 - ta)
    rgb = (top[..., :3] * ta + bottom[..., :3] * ba * (1 - ta)) / np.maximum(a, 1e-6)
    return np.dstack([rgb, a * 255]).round().astype(np.uint8)


def blur(f, n=1):
    for _ in range(n):
        p = np.pad(f, 1)
        f = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2 * p[1:-1, 1:-1]) / 6
    return f


def with_halo(heat, strength=0.55, reach=2):
    """add the soft glow around hot pixels: a blurred copy, kept in the low-alpha part of the ramp."""
    return np.maximum(heat, np.minimum(blur(heat, reach) * strength, 0.18))


def ball(size, blobs, rng=None, grain=0.0):
    """heat / density field from soft round blobs [(cx, cy, r, peak)], optionally grainy (1px)."""
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    f = np.zeros((size, size))
    for cx, cy, r, peak in blobs:
        f = np.maximum(f, peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)))
    if grain:
        f = f * (1 + grain * (rng.random(f.shape) - 0.5))
    return f


def sparks(f, rng, n, center, speed, heat, spread=math.pi * 2, aim=0.0, tail=0):
    """scatter n single-pixel particles outward from center; tail adds 1-2 dimmer pixels pointing back."""
    h, w = f.shape
    for _ in range(n):
        ang = aim + (rng.random() - 0.5) * spread
        d = speed[0] + rng.random() * (speed[1] - speed[0])
        x, y = center[0] + math.cos(ang) * d, center[1] + math.sin(ang) * d
        hv = heat[0] + rng.random() * (heat[1] - heat[0])
        for k in range(tail + 1):
            xi, yi = int(x - k * math.cos(ang)), int(y - k * math.sin(ang))
            if 0 <= xi < w and 0 <= yi < h:
                f[yi, xi] = max(f[yi, xi], hv * (1 - 0.35 * k))
    return f


def dots(size, rng, n, center, speed, cols, spread, aim, alpha=255, big=0):
    """material particles (not glowing): 1px dots in the given colours, `big` of them 2px."""
    im = np.zeros((size, size, 4), np.uint8)
    for k in range(n):
        ang = aim + (rng.random() - 0.5) * spread
        d = speed[0] + rng.random() * (speed[1] - speed[0])
        x, y = int(center[0] + math.cos(ang) * d), int(center[1] + math.sin(ang) * d)
        c = hex_rgb(cols[rng.integers(len(cols))])
        a = alpha if np.isscalar(alpha) else int(rng.integers(*alpha))
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))[:3 if k < big else 1]:
            if 0 <= y + dy < size and 0 <= x + dx < size:
                im[y + dy, x + dx] = (*c, a)
        if k < big and 0 <= y + 1 < size and 0 <= x + 1 < size:  # shaded corner of a 2px chunk
            im[y + 1, x + 1] = (*(np.array(c) * 0.6).astype(int), a)
    return im


def margin(im, m=1):
    """clear the outer m pixels so nothing is cut at the cell edge."""
    im = im.copy()
    if m == 0:
        return im
    im[:m], im[-m:], im[:, :m], im[:, -m:] = 0, 0, 0, 0
    return im


def star(size, c, rays, core=1.0):
    """compact spark: 2x2 white core at c (top-left of the core) and short rays [(dx, dy, length)] fading outwards."""
    f = np.zeros((size, size))
    x0, y0 = c
    f[y0:y0 + 2, x0:x0 + 2] = [[core, core * 0.92], [core * 0.92, core * 0.84]]
    for dx, dy, n in rays:
        sx = x0 + (1 if dx > 0 else 0)
        sy = y0 + (1 if dy > 0 else 0)
        for d in range(1, n + 1):
            f[sy + dy * d, sx + dx * d] = max(f[sy + dy * d, sx + dx * d], 0.8 - 0.2 * d)
    return f


def sheet(name, cells, cell, cols):
    w, h = cell
    rows = -(-len(cells) // cols)
    out = Image.new("RGBA", (w * cols, h * rows))
    rects = {}
    for k, (label, im) in enumerate(cells):
        assert im.shape[:2] == (h, w), (label, im.shape)
        x, y = (k % cols) * w, (k // cols) * h
        out.paste(Image.fromarray(im), (x, y))
        rects[label] = {"x": x, "y": y, "w": w, "h": h}
    args.out.mkdir(parents=True, exist_ok=True)
    out.save(args.out / f"{name}.png")
    (args.out / f"{name}.json").write_text(json.dumps({"image": f"{name}.png", "cell": {"w": w, "h": h},
                                                       "frames": rects}, indent=2))
    s = args.preview_scale
    bg = Image.new("RGBA", out.size, BG)
    bg.alpha_composite(out)
    bg.resize((out.width * s, out.height * s), Image.NEAREST).save(args.out / f"{name}_preview.png")
    print(f"{name}: {len(cells)} frames {w}x{h} -> {out.width}x{out.height}")


# ---------------------------------------------------------------- 4. stone projectile (8x8)
STONE = [hex_rgb(h) for h in ("#2c2329", "#41363a", "#5a4c4a", "#76655c", "#927f70", "#b09c8a")]
DUST = [hex_rgb(h) for h in ("#7a6a5c", "#5e5048")]


def stone(angle, rng):
    """small lumpy stone (about 4x3) lit from the upper left, coloured outline, a faint dust trail behind it."""
    yy, xx = np.mgrid[0:10, 0:10] + 0.5
    cx, cy = 5.4, 5.0
    u, v = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle), -(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)
    mask = (u / 2.1) ** 2 + (v / 1.55) ** 2 <= 1
    lit = -((xx - cx) + (yy - cy)) / 2.5 + 0.35 * (rng.random((10, 10)) - 0.5)
    idx = np.clip(np.round(3 + 1.6 * lit), 2, 5).astype(int)
    im = np.zeros((10, 10, 4), np.uint8)
    im[mask, :3] = np.array(STONE)[idx[mask]]
    im[mask, 3] = 255
    ring, col = selective_outline(im, mask, floor=0.32)
    im[ring, :3] = col[ring].astype(np.uint8)
    im[ring, 3] = 255
    for x, a in ((2, 70), (1, 40)):  # dust trail on the stone's row
        if im[5, x, 3] == 0:
            im[5, x] = (*DUST[0], a)
    im[4 if angle else 6, 1] = (*DUST[1], 30)
    return im[1:-1, 1:-1]


rng = np.random.default_rng(4)
hit = np.zeros((8, 8, 4), np.uint8)  # light fragments flying apart, a little dust, nothing dark in the middle
for (x, y), c in (((1, 1), "#c8c2ba"), ((5, 1), "#b0aaa4"), ((6, 4), "#c8c2ba"), ((1, 5), "#948e88"),
                  ((4, 6), "#b0aaa4"), ((2, 3), "#d8d2c8")):
    hit[y, x] = (*hex_rgb(c), 255)
for x, y in ((4, 3), (3, 5), (5, 5)):
    hit[y, x] = (*DUST[0], 100)
vanish = np.zeros((8, 8, 4), np.uint8)
for (x, y), a in (((2, 2), 110), ((5, 3), 120), ((3, 5), 95), ((6, 6), 90)):
    vanish[y, x] = (*DUST[0], a)
sheet("stone_projectile", [("fly_a", stone(0.0, rng)), ("fly_b", stone(math.pi / 2, rng)), ("hit", hit),
                           ("vanish", vanish)], (8, 8), 4)

# ---------------------------------------------------------------- 5. gun projectile (8x8)
fly = np.zeros((8, 8))
fly[3, 1:7] = [0.2, 0.32, 0.45, 0.6, 0.8, 0.97]  # red tail -> white tip
fly[3, 7] = 0.5
fly[2, 5:7] = fly[4, 5:7] = 0.3
g_hit = star(8, (3, 3), [(1, 0, 2), (-1, 0, 2), (0, -1, 2), (0, 1, 2), (1, -1, 1), (-1, 1, 1)])
g_van = np.zeros((8, 8))
g_van[4, 3], g_van[3, 4], g_van[2, 5] = 0.42, 0.3, 0.22
sheet("gun_projectile", [("fly", ramp_map(with_halo(fly, 0.6, 1), FIRE)),
                         ("hit", margin(ramp_map(with_halo(g_hit, 0.4, 1), FIRE))),
                         ("vanish", ramp_map(with_halo(g_van, 0.5, 1), FIRE))], (8, 8), 3)

# ---------------------------------------------------------------- 6. world effects (16x16)
rng = np.random.default_rng(6)
S = 16


def dig(cols, dust_col):
    """digging: grains thrown up and out from the bottom middle, a few 2px chunks, a few faint dust pixels."""
    im = dots(S, rng, 30, (7.5, 15.0), (2, 14), cols, math.pi * 0.95, -math.pi / 2, big=3)
    dust = dots(S, rng, 5, (7.5, 15.0), (1, 4), [dust_col], math.pi * 0.9, -math.pi / 2, alpha=(50, 80))
    return margin(over(im, dust))


def explosion(stage):
    f = np.zeros((S, S))
    smoke = np.zeros((S, S))
    if stage == 1:  # flash
        f = ball(S, [(7.5, 8.5, 2.6, 1.15)], rng, grain=0.2)
        f = sparks(f, rng, 4, (7.5, 8.5), (3, 4.5), (0.5, 0.8))
        f = with_halo(f, 0.7, 3)
    elif stage == 2:  # fireball
        f = ball(S, [(7.5, 8.0, 3.8, 1.1), (9.5, 6.5, 2.6, 0.9), (5.5, 9.5, 2.6, 0.85)], rng, grain=0.45)
        f = sparks(f, rng, 10, (7.5, 8.0), (3.5, 5.0), (0.45, 0.85), tail=1)
        f = with_halo(f, 0.6, 1)
    elif stage == 3:  # breaking up: white-yellow core, orange ring, red edge crumbling, embers, smoke on top
        yy, xx = np.mgrid[0:S, 0:S] + 0.5
        r = np.hypot(xx - 7.5, yy - 8.0)
        f = np.maximum(ball(S, [(7.5, 8.0, 4.3, 1.25)]), ball(S, [(7.5, 8.0, 5.6, 0.62)], rng, grain=0.5))
        f[(r > 4.5) & (rng.random((S, S)) < 0.08)] *= 0.35  # holes only out in the cooling edge
        f = sparks(f, rng, 12, (7.5, 8.0), (5.5, 7.0), (0.35, 0.75))  # sparse embers out to the full 14px
        f = with_halo(f, 0.45, 1)
        smoke = ball(S, [(8.0, 4.5, 3.0, 0.5), (5.0, 5.0, 2.2, 0.38), (11.0, 5.0, 2.2, 0.38)], rng, grain=0.9)
    else:  # smoke with a few dying embers
        smoke = ball(S, [(5.8, 9.5, 3.0, 0.85), (10.2, 9.0, 3.0, 0.8), (8.0, 6.2, 3.0, 0.75)], rng, grain=0.9)
        smoke[rng.random((S, S)) < 0.06] *= 0.4
        f = sparks(f, rng, 7, (7.5, 8.0), (3, 6), (0.28, 0.5))
        f = with_halo(f, 0.4, 1)
    edge = np.minimum.outer(np.minimum(np.arange(S), S - 1 - np.arange(S)), np.minimum(np.arange(S), S - 1 - np.arange(S)))
    f = f * np.clip(0.45 + edge / 4, 0, 1)  # fade towards the cell border so the glow is not cut square
    return margin(over(ramp_map(f, FIRE), ramp_map(smoke, SMOKE)))


def splash(body, light, ring, alpha, n=12, highlight=None):
    """n separate 1px droplets in an upward fan (no two touching) and a thin translucent ring at the base."""
    im = np.zeros((S, S, 4), np.uint8)
    placed = 0
    while placed < n:
        ang = -math.pi / 2 + (rng.random() - 0.5) * math.pi * 0.85
        d = 3 + rng.random() * 9
        x, y = int(7.5 + math.cos(ang) * d * 0.8), int(14 + math.sin(ang) * d)
        if not (1 <= x < S - 1 and 1 <= y < 13) or im[y - 1:y + 2, x - 1:x + 2, 3].any():
            continue
        im[y, x] = (*hex_rgb(light if y < 7 else body), int(rng.integers(*alpha)))
        placed += 1
    for x in range(3, 13):  # ring seen from the side: two short rows at the base, brighter at its ends
        end = x in (3, 4, 11, 12)
        im[14 if end else 15 - (x % 2 == 0 and 5 < x < 10), x] = (*hex_rgb(ring), 140 if end else 100)
    if highlight:  # amber glints so dark oil still shows on black
        for x, y in ((6, 4), (10, 8), (4, 9), (9, 3), (8, 11), (12, 6)):
            if im[y, x, 3]:
                im[y, x] = (*hex_rgb(highlight), 255)
            else:
                im[y + 1, x] = (*hex_rgb(highlight), 255)
    return im


def aim():
    f = np.zeros((S, S))
    for k in (3, 4, 5):  # four short arms around an empty centre, brightest nearest the middle
        hv = (1.0, 0.9, 0.75)[k - 3]
        f[8 - k, 7] = f[8 + k, 7] = f[8, 7 - k] = f[8, 7 + k] = hv
    im = ramp_map(f, [(.7, "#f4f2ff", 255)])
    halo = np.minimum(blur(f, 1) * 0.9, 1)
    return over(im, ramp_map(halo, [(.25, "#ff7a5a", 70), (.1, "#c84a3a", 36)]))


def pickup():
    f = np.zeros((S, S))
    for (x, y), s in (((7, 3), 1.0), ((11, 6), 0.8), ((2, 7), 0.8), ((8, 9), 0.6), ((11, 12), 0.5),
                      ((6, 12), 0.4)):
        f[y, x] = s
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            f[y + dy, x + dx] = max(f[y + dy, x + dx], s * 0.62)
    f = with_halo(f, 0.55, 1)
    gold = [(.9, "#fffef0", 255), (.6, "#fff4a0", 255), (.42, "#ffd64c", 255), (.28, "#e8a032", 220),
            (.13, "#f0c040", 70), (.06, "#d09a2c", 36)]
    return ramp_map(f, gold)


def hit():
    """compact white core with six short rays (crisp star), a couple of loose sparks."""
    f = star(S, (7, 7), [(1, 0, 3), (-1, 0, 3), (0, -1, 3), (0, 1, 3), (1, -1, 1), (-1, 1, 1)], core=1.05)
    f[3, 11], f[12, 4] = 0.45, 0.35
    return margin(ramp_map(with_halo(f, 0.45, 1), FIRE))


cells = [
    ("dig_dirt", dig(["#875a42", "#a2714f", "#714735", "#5d392b"], "#5d4434")),
    ("dig_sand", dig(["#a68c66", "#c2a679", "#8e7654", "#796447"], "#7a6648")),
    ("dig_rock", dig(["#9ca4b4", "#bcc4d2", "#848c9c", "#747c8c"], "#6a707c")),
    ("explode_1", explosion(1)),
    ("explode_2", explosion(2)),
    ("explode_3", explosion(3)),
    ("explode_4", explosion(4)),
    ("splash_water", splash("#6ab0ec", "#d0f0ff", "#7ab8ec", (200, 245), n=13)),
    ("splash_oil", splash("#5a4630", "#7a6640", "#6a5838", (230, 252), highlight="#e0b048")),
    ("smoke", ramp_map(ball(S, [(6.5, 9.0, 3.4, 0.8), (9.5, 8.0, 3.6, 0.85), (8.0, 5.5, 3.0, 0.7)], rng,
                            grain=0.9), SMOKE)),
    ("aim", aim()),
    ("pickup", pickup()),
    ("hit", hit()),
]
sheet("world_effects", cells, (16, 16), 4)
