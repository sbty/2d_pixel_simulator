"""Turn render_sprites.py output into finished pixel-art sprites and a sprite sheet.

usage: python pixelize.py out/sprites/name [--colors 16 | --palette pal.hex] [--outline shade|dark|none]
                          [--outline-color #1a1020] [--no-clean] [--preview-scale 4]

Reads <dir>/raw/*.png + meta.json, writes:
  <dir>/sprites/d<yaw>_f<frame>.png   finished sprites
  <dir>/sheet.png + sheet.json        rows = directions, columns = frames (Aseprite-style frame rects)
  <dir>/preview.png                   sheet upscaled with nearest neighbour, on a grey background
One palette is shared by every frame so all directions stay consistent.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ops import apply_palette, clean, hex_rgb, load_palette, median_cut, outline

parser = argparse.ArgumentParser()
parser.add_argument("dir", type=Path)
parser.add_argument("--colors", type=int, default=16, help="palette size when --palette is not given")
parser.add_argument("--palette", type=Path, help=".hex (one RRGGBB per line) or an image whose pixels are the palette")
parser.add_argument("--outline", choices=["shade", "dark", "none"], default="shade",
                    help="shade = darker version of the neighbouring color, dark = one fixed color")
parser.add_argument("--outline-color", default="#1a1020")
parser.add_argument("--no-clean", action="store_true", help="keep isolated single pixels")
parser.add_argument("--preview-scale", type=int, default=4)
parser.add_argument("--no-trim", action="store_true",
                    help="keep the full render size instead of cropping every sprite to the shared bounding box")
args = parser.parse_args()

meta = json.loads((args.dir / "meta.json").read_text())
clips, dirs, size = meta["clips"], meta["dirs"], meta["size"]
# sheet layout: one row per (clip, direction), one column per frame
layout = {f"{c}_d{d:03d}_f{i:02d}": (r * len(dirs) + k, i)
          for r, c in enumerate(clips) for k, d in enumerate(dirs) for i in range(clips[c]["frames"])}
names = list(layout)
frames ={n: np.asarray(Image.open(args.dir / "raw" / f"{n}.png").convert("RGBA")).copy() for n in names}
masks = {n: im[..., 3] >= 128 for n, im in frames.items()}

palette = load_palette(args.palette) if args.palette else median_cut(
    list(frames.values()), list(masks.values()), args.colors)

done = {}
for n in names:
    im, mask = frames[n], masks[n]
    apply_palette(im, mask, palette)
    if not args.no_clean:
        im[..., :3] = clean(im[..., :3], mask)
    if args.outline != "none":
        im = outline(im, mask, hex_rgb(args.outline_color) if args.outline == "dark" else None)
    done[n] = Image.fromarray(im)

# crop every sprite to the bounding box shared by all of them, so empty margins go but alignment stays
box = (0, 0, size, size)
if not args.no_trim:
    boxes = [im.getbbox() for im in done.values() if im.getbbox()]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    done = {n: im.crop(box) for n, im in done.items()}
w, h = box[2] - box[0], box[3] - box[1]

out_dir = args.dir / "sprites"
out_dir.mkdir(exist_ok=True)
cols = max(c["frames"] for c in clips.values())
sheet = Image.new("RGBA", (w * cols, h * len(clips) * len(dirs)), (0, 0, 0, 0))
rects = {}
for n, sprite in done.items():
    sprite.save(out_dir / f"{n}.png")
    row, col = layout[n]
    sheet.paste(sprite, (col * w, row * h))
    rects[n] = {"frame": {"x": col * w, "y": row * h, "w": w, "h": h},
                "duration": clips[n.rsplit("_d", 1)[0]]["frame_ms"]}

sheet.save(args.dir / "sheet.png")
(args.dir / "sheet.json").write_text(json.dumps(
    {"frames": rects, "meta": {"image": "sheet.png", "size": {"w": sheet.width, "h": sheet.height},
                               "frame_size": {"w": w, "h": h}, "render_crop": box, "dirs": dirs, "clips": clips,
                               "rows": "clip-major: row = clip_index * len(dirs) + dir_index"}}, indent=2))

s = args.preview_scale


def on_bg(img):
    bg = Image.new("RGBA", img.size, (110, 120, 110, 255))
    bg.alpha_composite(img)
    return bg.resize((img.width * s, img.height * s), Image.NEAREST)


# preview.png: one row per clip with every direction side by side, first frame only
preview = Image.new("RGBA", (w * len(dirs), h * len(clips)))
for r, c in enumerate(clips):
    for k, d in enumerate(dirs):
        preview.paste(done[f"{c}_d{d:03d}_f00"], (k * w, r * h))
on_bg(preview).save(args.dir / "preview.png")
# <clip>.gif: every direction side by side, animated
for c, info in clips.items():
    if info["frames"] < 2:
        continue
    gif = []
    for i in range(info["frames"]):
        strip = Image.new("RGBA", (w * len(dirs), h))
        for k, d in enumerate(dirs):
            strip.paste(done[f"{c}_d{d:03d}_f{i:02d}"], (k * w, 0))
        gif.append(on_bg(strip).convert("RGB"))
    gif[0].save(args.dir / f"{c}.gif", save_all=True, append_images=gif[1:],
                duration=info["frame_ms"], loop=0)
print(f"palette {len(palette)} colors, {len(names)} sprites, {len(clips)} clips -> {args.dir}")
