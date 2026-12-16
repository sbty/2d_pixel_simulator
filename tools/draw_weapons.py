"""Draw weapon overlay sprites directly as crisp pixel art (matching character art direction).

usage: python tools/draw_weapons.py --out out/game [--preview-scale 8]

Writes shotgun.png (16x8 px, right-facing horizontal stance, grip rotation origin at (5, 4), intended display scale
2x = 32x16 px matching characterScale = 2), shotgun.json, and shotgun_preview.png on the #0b0a10 cave background.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ops import hex_rgb

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--preview-scale", type=int, default=8)
args = parser.parse_args()

BG = (11, 10, 16, 255)


def rgba(h: str):
    return (*hex_rgb(h), 255)


def build_shotgun():
    w, h = 16, 8
    origin = {"x": 5, "y": 4}
    im = np.zeros((h, w, 4), dtype=np.uint8)
    cmap = {
        "H": rgba("#dceafa"),
        "L": rgba("#adc6e8"),
        "B": rgba("#adc6e8"),
        "M": rgba("#6b82a6"),
        "D": rgba("#3e4a63"),
        "G": rgba("#e8b93a"),
        "W": rgba("#b87352"),
        "w": rgba("#8f5532"),
        "F": rgba("#b87352"),
        "d": rgba("#5c341e"),
    }
    rows = [
        "................",
        ".............H..",
        ".....BBBBHHHHHL.",
        "...wwGMMMMMMMDD.",
        ".WWwdd..FFFd....",
        ".Wdd.d..........",
        ".dd.............",
        "................",
    ]
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in cmap:
                im[y, x] = cmap[ch]

    opaque = im[..., 3] > 0
    outline_mask = np.zeros((h, w), dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.zeros_like(opaque)
        sy0, sy1 = max(0, dy), h + min(0, dy)
        sx0, sx1 = max(0, dx), w + min(0, dx)
        shifted[sy0:sy1, sx0:sx1] = opaque[sy0 - dy:sy1 - dy, sx0 - dx:sx1 - dx]
        outline_mask |= shifted & ~opaque
    im[outline_mask] = rgba("#1d1628")
    return im, origin


args.out.mkdir(parents=True, exist_ok=True)
shotgun_arr, origin = build_shotgun()
out_png = args.out / "shotgun.png"
Image.fromarray(shotgun_arr, "RGBA").save(out_png)

colors = int(len(np.unique(shotgun_arr[shotgun_arr[..., 3] > 0][:, :3], axis=0)))
meta = {
    "image": "shotgun.png",
    "size": {"w": int(shotgun_arr.shape[1]), "h": int(shotgun_arr.shape[0])},
    "origin": origin,
    "displayScale": 2,
    "palette": colors,
}
(args.out / "shotgun.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

scale = args.preview_scale
prev = Image.new("RGBA", ((shotgun_arr.shape[1] + 2) * scale, (shotgun_arr.shape[0] + 2) * scale), BG)
prev.alpha_composite(
    Image.fromarray(shotgun_arr, "RGBA").resize((shotgun_arr.shape[1] * scale, shotgun_arr.shape[0] * scale), Image.NEAREST),
    (scale, scale),
)
prev.save(args.out / "shotgun_preview.png")
print(f"shotgun.png ({shotgun_arr.shape[1]}x{shotgun_arr.shape[0]}, {colors} colors, origin={origin}) -> {out_png}")
