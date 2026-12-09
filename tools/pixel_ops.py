"""Palette, cleanup and outline steps shared by pixelize.py and game_sheet.py."""
from pathlib import Path

import numpy as np
from PIL import Image

NEIGHBOURS = [(0, 1), (0, -1), (1, 0), (-1, 0)]


def srgb_to_oklab(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = c @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                        [0.5363325363, 0.6806995451, 0.2817188376],
                        [0.0514459929, 0.1073969566, 0.6299787005]])
    return np.cbrt(lms) @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                                    [0.7936177850, -2.4285922050, 0.7827717662],
                                    [-0.0040720468, 0.4505937099, -0.8086757660]])


def oklab_to_srgb(lab):
    lms = lab @ np.array([[1.0, 1.0, 1.0],
                          [0.3963377774, -0.1055613458, -0.0894841775],
                          [0.2158037573, -0.0638541728, -1.2914855480]])
    c = (lms ** 3) @ np.array([[4.0767416621, -1.2684380046, -0.0041960863],
                               [-3.3077115913, 2.6097574011, -0.7034186147],
                               [0.2309699292, -0.3413193965, 1.7076147010]])
    c = np.clip(c, 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.clip(c * 255 + 0.5, 0, 255)


def load_palette(path: Path):
    if path.suffix.lower() == ".hex":
        lines = [l.strip().lstrip("#") for l in path.read_text().splitlines() if l.strip()]
        return np.array([[int(l[i:i + 2], 16) for i in (0, 2, 4)] for l in lines], np.uint8)
    return np.unique(np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3), axis=0)


def median_cut(images, masks, colors):
    """one palette for the opaque pixels of every image."""
    opaque = np.concatenate([im[m][:, :3] for im, m in zip(images, masks)])
    q = Image.fromarray(opaque[None, :, :]).quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                                                      dither=Image.Dither.NONE)
    return np.unique(np.array(q.getpalette()[:3 * colors], np.uint8).reshape(-1, 3), axis=0)


def apply_palette(im, mask, palette):
    """snap opaque pixels to the nearest palette color (in OKLab), clear the rest. Modifies im."""
    lab = srgb_to_oklab(im[mask][:, :3].astype(np.float32))
    idx = ((lab[:, None, :] - srgb_to_oklab(palette.astype(np.float32))[None]) ** 2).sum(-1).argmin(1)
    im[mask, :3] = palette[idx]
    im[mask, 3] = 255
    im[~mask] = 0
    return im


def shift(a, dy, dx):
    return np.roll(np.roll(a, dy, 0), dx, 1)


def clean(rgb, mask):
    # replace a pixel that matches none of its 4 neighbours when 3+ of them agree on one color
    out = rgb.copy()
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        cols = [tuple(rgb[y + dy, x + dx]) for dy, dx in NEIGHBOURS
                if 0 <= y + dy < h and 0 <= x + dx < w and mask[y + dy, x + dx]]
        if len(cols) < 3 or tuple(rgb[y, x]) in cols:
            continue
        best = max(set(cols), key=cols.count)
        if cols.count(best) >= 3:
            out[y, x] = best
    return out


def outline(rgba, mask, fixed=None):
    """1px ring around mask: a darker version of the neighbouring color, or the fixed RGB color."""
    ring = np.zeros_like(mask)
    color = np.zeros(rgba.shape[:2] + (3,), np.float32)
    for dy, dx in NEIGHBOURS:
        src = shift(mask, dy, dx) & ~mask & ~ring
        color[src] = shift(rgba[..., :3], dy, dx)[src]
        ring |= src
    if fixed is not None:
        color[:] = fixed
    else:
        color *= 0.35
    rgba[ring, :3] = color[ring].astype(np.uint8)
    rgba[ring, 3] = 255
    return rgba


def selective_outline(rgba, mask, lit=0.09, shade=0.2, floor=0.3, tint=(0.008, -0.03)):
    """coloured 1px ring (no fixed black): the neighbouring colour made darker in OKLab, less saturated and pushed
    towards blue-violet; darker below / right (away from the upper-left light) than above / left, never darker than
    L=floor so it still reads against a near-black background. Returns (ring mask, float RGB per pixel)."""
    ring = np.zeros_like(mask)
    color = np.zeros(rgba.shape[:2] + (3,), np.float32)
    drop = np.zeros(mask.shape, np.float32)
    # bottom / right first so a pixel touching both sides takes the shadow side
    for (dy, dx), d in (((1, 0), shade), ((0, 1), shade), ((-1, 0), lit), ((0, -1), lit)):
        src = shift(mask, dy, dx) & ~mask & ~ring
        color[src] = shift(rgba[..., :3], dy, dx)[src]
        drop[src] = d
        ring |= src
    lab = srgb_to_oklab(color[ring])
    lab[:, 0] = np.maximum(lab[:, 0] - drop[ring], np.minimum(lab[:, 0], floor))
    lab[:, 1:] = lab[:, 1:] * 0.7 + np.array(tint)
    out = np.zeros_like(color)
    out[ring] = oklab_to_srgb(lab)
    return ring, out


def hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
