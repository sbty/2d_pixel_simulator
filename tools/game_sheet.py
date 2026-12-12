"""Pack chosen render_sprites.py frames into a fixed-grid game sprite sheet at a small cell size.

usage: python game_sheet.py out/sprites/name --frames idle:0 walk:0 walk:2 ... --cell 16x24 --cols 4
                            --out out/game/player.png [--colors 24 | --palette pal.hex]
                            [--outline selective|shade|dark|none] [--outline-colors 6] [--despeckle 0.1]
                            [--lift-dark 45] [--face] [--shift die:0=2,1] [--stamp throw:1=12,7]

Render big (e.g. --size 128) and let this script shrink: the box shared by the --fit frames (default: all) is scaled
by one factor to fit the cell with 1px left for the outline on each side; every frame is box-filtered (premultiplied)
with that same scale and offset, thresholded to hard alpha (no AA fringe), snapped to one shared palette, cleaned and
outlined. --outline selective (default) draws a coloured ring instead of a black one: each ring pixel is the colour
next to it, darker (more so below / right, away from the light) and shifted to blue-violet, but kept above the cave
background's brightness; the ring colours are reduced to --outline-colors shared colours.
Clean-up for tiny sprites: --despeckle T replaces a pixel whose OKLab lightness differs by more than T from all 4
neighbours; --lift-dark V moves edge pixels darker than luma V one palette step lighter so dark clothes still read
on the cave background; --max-luma caps the palette's brightest colours.
--face (goblins): green skin found in the big render is recoloured to a darker olive ramp (--skin); the head is
located in the render and gets two --eye pixels under a dark brow at its front (sprites face right) and a 2px pointed
ear tip sticking out at the back. --stamp frame=x,y draws a 2x2 grey stone (one light pixel) at cell x,y.
--shift frame=dx,dy moves one frame inside its cell (sampled again, so nothing is cut), e.g. a fallen body.
Frames keep their relative position (feet on the cell's last-but-one row, the box centred), so the sprite does not
jitter; parts of non-fit frames reaching past the cell (a raised weapon) are cut and reported.
Writes <out>.png, <out>.json (frame rects by name, in --frames order) and <out>_preview.png (x6 on the game's
#0b0a10 cave background).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from pixel_ops import (apply_palette, clean, hex_rgb, load_palette, median_cut, oklab_to_srgb, outline,
                       selective_outline, shift, srgb_to_oklab)

parser = argparse.ArgumentParser()
parser.add_argument("dir", type=Path)
parser.add_argument("--frames", nargs="+", required=True, help="clip:index, in sheet order (left to right, top down)")
parser.add_argument("--cell", required=True, help="WxH in pixels")
parser.add_argument("--cols", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--colors", type=int, default=24, help="sprite colours, not counting the outline")
parser.add_argument("--palette", type=Path)
parser.add_argument("--outline", choices=["selective", "shade", "dark", "none"], default="selective")
parser.add_argument("--outline-colors", type=int, default=6, help="colours shared by every selective outline")
parser.add_argument("--outline-color", default="#1a1020")
parser.add_argument("--brightness", type=float, default=1.0, help="applied before the palette (tiny sprites read better lighter)")
parser.add_argument("--saturation", type=float, default=1.0)
parser.add_argument("--contrast", type=float, default=1.0)
parser.add_argument("--sharpen", type=float, default=0.0, help="unsharp-mask strength after shrinking (e.g. 0.8): "
                                                                 "keeps small details such as the face apart")
parser.add_argument("--sample", choices=["box", "crisp"], default="box",
                    help="crisp picks the OKLab medoid opaque pixel per cell window so different materials do not blend")
parser.add_argument("--alpha-cut", type=int, default=128, help="alpha threshold (0-255) for opaque cell coverage")
parser.add_argument("--min-luma", type=float, default=0.0, help="lift dark interior pixels up to this luma before palette")
parser.add_argument("--posterize", type=int, default=0, help="snap OKLab lightness into N stepped cel bands")
parser.add_argument("--clean-passes", type=int, default=1, help="passes of isolated-pixel cleanup")
parser.add_argument("--yaw", type=int, help="direction to use (default: the first one rendered)")
parser.add_argument("--fit", nargs="+", help="frames (from --frames) that set the scale and position; anything "
                                             "of the other frames falling outside the cell is cut (default: all)")
parser.add_argument("--despeckle", type=float, default=0.0, help="OKLab L step that makes a lone pixel a speckle")
parser.add_argument("--lift-dark", type=float, default=0.0, help="edge pixels with luma below this get one step lighter")
parser.add_argument("--max-luma", type=float, default=0.0, help="cap palette colours at this luma (0-255)")
parser.add_argument("--face", action="store_true", help="goblin face: olive skin ramp, eyes, pointed ear")
parser.add_argument("--skin", default="#23281a,#2f3722,#3e4829,#505c31,#647039,#7b8746", help="skin ramp, dark..light")
parser.add_argument("--eye", default="#e8d050")
parser.add_argument("--shift", nargs="*", default=[], help="frame=dx,dy in cell pixels")
parser.add_argument("--stamp", nargs="*", default=[], help="frame=x,y: a small stone at that cell pixel")
args = parser.parse_args()

cw, ch = (int(v) for v in args.cell.lower().split("x"))
meta = json.loads((args.dir / "meta.json").read_text())
yaw = args.yaw if args.yaw is not None else meta["dirs"][0]
names = [f"{c}_d{yaw:03d}_f{int(i):02d}" for c, i in (f.split(":") for f in args.frames)]
big = [Image.open(args.dir / "raw" / f"{n}.png").convert("RGBA") for n in names]

fit = [names[args.frames.index(f)] for f in args.fit] if args.fit else names
boxes = [im.getbbox() for n, im in zip(names, big) if n in fit]
box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
bw, bh = box[2] - box[0], box[3] - box[1]
pad = 0 if args.outline == "none" else 1
scale = min((cw - 2 * pad) / bw, (ch - 2 * pad) / bh)
ox = (cw - bw * scale) / 2  # where the box's left / top edge lands in the cell
oy = ch - pad - bh * scale

def per_frame(opts):
    out = {}
    for o in opts:
        f, v = o.split("=")
        out[f] = tuple(int(c) for c in v.split(","))
    return out


shifts, stamps = per_frame(args.shift), per_frame(args.stamp)


def skin_of(rgba):
    """green-hued, not too dark or grey pixels: goblin skin (cloth is brown, hair grey)."""
    hsv = np.asarray(Image.fromarray(rgba[..., :3]).convert("HSV")).astype(int)
    return (rgba[..., 3] >= 128) & (hsv[..., 0] >= 28) & (hsv[..., 0] <= 120) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 30)


def head_box(rgba):
    """bbox (x0, y0, x1, y1) of the skin blob containing the topmost skin, grown through skin pixels."""
    skin = skin_of(rgba)
    ys, xs = np.nonzero(skin)
    top = ys.min()
    region = np.zeros_like(skin)
    sel = ys < top + 6
    region[ys[sel], xs[sel]] = True
    for _ in range(200):
        grown = (region | shift(region, 1, 0) | shift(region, -1, 0) | shift(region, 0, 1) | shift(region, 0, -1)) & skin
        if (grown == region).all():
            break
        region = grown
    ys, xs = np.nonzero(region)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def crisp_medoid_sample(padded_rgba, win, out_w, out_h, alpha_box, alpha_cut):
    x0, y0, x1, y1 = win
    step_x, step_y = (x1 - x0) / out_w, (y1 - y0) / out_h
    H, W = padded_rgba.shape[:2]
    out = np.zeros((out_h, out_w, 4), np.uint8)
    mask = alpha_box >= alpha_cut
    for ty in range(out_h):
        sy0 = max(0, int(np.floor(y0 + ty * step_y)))
        sy1 = min(H, max(sy0 + 1, int(np.ceil(y0 + (ty + 1) * step_y))))
        for tx in range(out_w):
            if not mask[ty, tx]:
                continue
            sx0 = max(0, int(np.floor(x0 + tx * step_x)))
            sx1 = min(W, max(sx0 + 1, int(np.ceil(x0 + (tx + 1) * step_x))))
            patch = padded_rgba[sy0:sy1, sx0:sx1]
            op = patch[patch[..., 3] >= 128][:, :3]
            if len(op) == 0:
                op = patch.reshape(-1, 4)[:, :3]
            lab = srgb_to_oklab(op.astype(np.float32))
            diff = (lab - np.median(lab, axis=0)) * np.array([1.0, 1.5, 1.5], np.float32)
            pick = op[(diff ** 2).sum(1).argmin()]
            out[ty, tx] = (pick[0], pick[1], pick[2], 255)
    return out


# each cell is sampled with a 1px border (so outlines at the edge are computed right) and cropped afterwards
big_w = big[0].width
cells, masks, clipped, skins, heads = [], [], [], [], []
for f, im in zip(args.frames, big):
    sx, sy = shifts.get(f, (0, 0))
    if args.sample == "crisp":
        src_rgb = im.convert("RGB")
        for enhance, val in ((ImageEnhance.Brightness, args.brightness), (ImageEnhance.Contrast, args.contrast),
                             (ImageEnhance.Color, args.saturation)):
            if val != 1.0:
                src_rgb = enhance(src_rgb).enhance(val)
        im_use = Image.merge("RGBA", (*src_rgb.split(), im.getchannel("A")))
    else:
        im_use = im
    padded = Image.new("RGBA", (big_w * 3, im.height * 3))
    padded.paste(im_use, (big_w, im.height))
    x0, y0 = big_w + box[0] - (ox + 1 + sx) / scale, im.height + box[1] - (oy + 1 + sy) / scale
    if args.face:  # skin mask sampled like the colours; head box mapped to cell pixels
        raw = np.asarray(im)
        sk = np.dstack([np.repeat(skin_of(raw)[..., None] * 255, 3, 2), raw[..., 3:]]).astype(np.uint8)
        pk = Image.new("RGBA", padded.size)
        pk.paste(Image.fromarray(sk), (big_w, im.height))
        hb = head_box(raw)
        to_cell = lambda X, Y: ((X + big_w - x0) * scale, (Y + im.height - y0) * scale)
        heads.append((*to_cell(hb[0], hb[1]), *to_cell(hb[2], hb[3])))
    win = (x0, y0, x0 + (cw + 2) / scale, y0 + (ch + 2) / scale)
    small = padded.convert("RGBa").resize((cw + 2, ch + 2), Image.BOX, box=win).convert("RGBA")
    if args.face:
        skins.append(np.asarray(pk.resize((cw + 2, ch + 2), Image.BOX, box=win))[..., 0] >= 128)
    if args.sample == "crisp":
        cell = crisp_medoid_sample(np.asarray(padded), win, cw + 2, ch + 2, np.asarray(small.getchannel("A")), args.alpha_cut)
        m_op = cell[..., 3] >= 128
        if args.min_luma > 0 and m_op.any():
            rgb_f = cell[m_op][:, :3].astype(np.float32)
            lum = rgb_f @ np.array([0.299, 0.587, 0.114], np.float32)
            dark = lum < args.min_luma
            if dark.any():
                gain = (args.min_luma / np.maximum(lum[dark], 8.0))[:, None]
                rgb_f[dark] = np.clip(rgb_f[dark] * gain + 4.0, 0, 255)
                cell[m_op, :3] = rgb_f.astype(np.uint8)
        if args.posterize > 1 and m_op.any():
            lab = srgb_to_oklab(cell[m_op][:, :3].astype(np.float32))
            l_min, l_max = float(lab[:, 0].min()), float(lab[:, 0].max())
            if l_max > l_min + 1e-3:
                levels = np.linspace(l_min, l_max, args.posterize)
                lab[:, 0] = levels[np.abs(lab[:, 0:1] - levels[None, :]).argmin(1)]
                cell[m_op, :3] = oklab_to_srgb(lab).astype(np.uint8)
        mask = cell[..., 3] >= 128
    else:
        rgb = small.convert("RGB")
        for enhance, val in ((ImageEnhance.Brightness, args.brightness), (ImageEnhance.Contrast, args.contrast),
                             (ImageEnhance.Color, args.saturation)):
            rgb = enhance(rgb).enhance(val)
        if args.sharpen:
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1, percent=int(100 * args.sharpen), threshold=0))
        small = Image.merge("RGBA", (*rgb.split(), small.getchannel("A")))
        cell = np.asarray(small).copy()
        mask = cell[..., 3] >= args.alpha_cut
    clipped.append(bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()))
    cells.append(cell)
    masks.append(mask)

if args.face:
    skins = [s & m for s, m in zip(skins, masks)]
    lum_all = np.concatenate([c[..., :3][s].astype(float) @ [0.299, 0.587, 0.114] for c, s in zip(cells, skins)])
    skin_ramp = np.array([hex_rgb(h) for h in args.skin.split(",")], np.uint8)
    skin_cuts = np.quantile(lum_all, np.linspace(0, 1, len(skin_ramp) + 1)[1:-1])
palette = load_palette(args.palette) if args.palette else median_cut(
    cells, [m & ~s for m, s in zip(masks, skins)] if args.face else masks, args.colors)
if args.max_luma:  # darken over-bright palette colours (keeps hue) so a sprite does not outshine real lights
    pl = palette.astype(float) @ [0.299, 0.587, 0.114]
    palette = np.clip(palette * np.minimum(1, args.max_luma / np.maximum(pl, 1))[:, None], 0, 255).astype(np.uint8)
pal_lab = srgb_to_oklab(palette.astype(np.float32))


def despeckle(cell, mask, t):
    lab = np.zeros(mask.shape)
    lab[mask] = srgb_to_oklab(cell[mask][:, :3].astype(np.float32))[:, 0]
    out = cell.copy()
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        nb = [(y + dy, x + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
              if 0 <= y + dy < h and 0 <= x + dx < w and mask[y + dy, x + dx]]
        if len(nb) < 3:
            continue
        ls = np.array([lab[q] for q in nb])
        if np.abs(ls - lab[y, x]).min() > t:
            out[y, x] = cell[nb[int(np.abs(ls - np.median(ls)).argmin())]]
    return out


def lift_dark(cell, mask, v):
    edge = mask & ~(shift(mask, 1, 0) & shift(mask, -1, 0) & shift(mask, 0, 1) & shift(mask, 0, -1))
    luma = cell[..., :3].astype(float) @ [0.299, 0.587, 0.114]
    for y, x in zip(*np.nonzero(edge & (luma < v))):
        lab = srgb_to_oklab(cell[y, x, :3].astype(np.float32)[None])[0]
        ok = pal_lab[:, 0] > lab[0] + 0.03
        if ok.any():
            d = ((pal_lab - lab - [0.08, 0, 0]) ** 2).sum(1) + 1e3 * ~ok
            cell[y, x, :3] = palette[d.argmin()]


def face(cell, mask, skin, head):
    lum = cell[..., :3].astype(float) @ [0.299, 0.587, 0.114]
    cell[skin, :3] = skin_ramp[np.searchsorted(skin_cuts, lum[skin])]
    hx0, hy0, hx1, hy1 = head
    ey = int(round(hy0 + 0.52 * (hy1 - hy0)))
    row = np.nonzero(mask[ey])[0]
    front = row[row < hx1 + 1].max() if len(row) else int(hx1) - 1
    for ex in (front - 2, front - 3):  # two eye pixels, one face pixel left in front of them
        cell[ey, ex] = (*hex_rgb(args.eye), 255)
    cell[ey + 1, front - 2, :3] = skin_ramp[0]  # dark lid / cheek shadow under the eye
    cell[ey - 1, front - 3:front - 1, :3] = skin_ramp[0]  # brow above, so the pair reads as eyes, not a visor slit
    ear_y = int(round(hy0 + 0.3 * (hy1 - hy0)))
    back = np.nonzero(mask[ear_y])[0].min()
    for dx, dy, c in ((-1, 0, 3), (-2, -1, 4)):  # pointed tip angled up and back
        if back + dx < 3:  # keep the tip and its outline inside the cell
            break
        cell[ear_y + dy, back + dx] = (*skin_ramp[c], 255)
        mask[ear_y + dy, back + dx] = True


def stamp(cell, mask, x, y):
    x, y = x + 1, y + 1  # cell arrays carry a 1px border
    for (dy, dx), c in (((0, 0), "#c8c8d0"), ((0, 1), "#8e8e98"), ((1, 0), "#8e8e98"), ((1, 1), "#62626c")):
        cell[y + dy, x + dx] = (*hex_rgb(c), 255)
        mask[y + dy, x + dx] = True


rows = -(-len(names) // args.cols)
sheet = Image.new("RGBA", (cw * args.cols, ch * rows), (0, 0, 0, 0))
rects, rings = {}, []
for k, (cell, mask) in enumerate(zip(cells, masks)):
    apply_palette(cell, mask, palette)
    for _ in range(max(1, args.clean_passes)):
        cell[..., :3] = clean(cell[..., :3], mask)
        if args.despeckle:
            cell[:] = despeckle(cell, mask, args.despeckle)
    if args.lift_dark:
        lift_dark(cell, mask, args.lift_dark)
    if args.face:
        face(cell, mask, skins[k], heads[k])
    if args.frames[k] in stamps:
        stamp(cell, mask, *stamps[args.frames[k]])
    if args.outline == "selective":
        rings.append(selective_outline(cell, mask))
    elif args.outline != "none":
        outline(cell, mask, hex_rgb(args.outline_color) if args.outline == "dark" else None)
if rings:  # one small shared set of outline colours for the whole sheet
    want = [np.dstack([c.astype(np.uint8), np.full(r.shape, 255, np.uint8)]) for r, c in rings]
    ring_pal = median_cut(want, [r for r, _ in rings], args.outline_colors)
    for cell, (ring, col), w in zip(cells, rings, want):
        cell[ring] = apply_palette(w.copy(), ring, ring_pal)[ring]
used = len(np.unique(np.concatenate([c[1:-1, 1:-1][c[1:-1, 1:-1, 3] > 0][:, :3] for c in cells]), axis=0))
for k, (n, cell) in enumerate(zip(names, cells)):
    x, y = (k % args.cols) * cw, (k // args.cols) * ch
    sheet.paste(Image.fromarray(cell[1:-1, 1:-1]), (x, y))
    rects[args.frames[k]] = {"x": x, "y": y, "w": cw, "h": ch}

args.out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(args.out)
args.out.with_suffix(".json").write_text(json.dumps(
    {"image": args.out.name, "cell": {"w": cw, "h": ch}, "frames": rects, "palette": used,
     "source": str(args.dir), "scale": scale}, indent=2))
bg = Image.new("RGBA", sheet.size, (11, 10, 16, 255))
bg.alpha_composite(sheet)
bg.resize((sheet.width * 6, sheet.height * 6), Image.NEAREST).save(args.out.with_name(args.out.stem + "_preview.png"))
cut = [f for f, c in zip(args.frames, clipped) if c]
print(f"{len(names)} frames, {used} colors, fit box {bw * scale:.1f}x{bh * scale:.1f} in {cw}x{ch} cells"
      + (f", cut at the cell edge: {' '.join(cut)}" if cut else "") + f" -> {args.out}")
