"""Image -> untextured mesh with Hunyuan3D-2mini (turbo), tuned for a 6GB GPU.

usage: python hunyuan_shape.py image.png [image2.png ...] [--out DIR] [--faces 20000] [--offload]
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import (
    DegenerateFaceRemover,
    FaceReducer,
    FloaterRemover,
    Hunyuan3DDiTFlowMatchingPipeline,
)

parser = argparse.ArgumentParser()
parser.add_argument("images", nargs="+", type=Path)
parser.add_argument("--out", type=Path, default=Path("out/hunyuan"))
parser.add_argument("--faces", type=int, default=20000, help="target face count after reduction")
parser.add_argument("--octree", type=int, default=256, help="mesh resolution (380 = finer, more VRAM)")
parser.add_argument("--steps", type=int, default=5)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--offload", action="store_true", help="CPU-offload submodels if VRAM runs out")
args = parser.parse_args()

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2mini",
    subfolder="hunyuan3d-dit-v2-mini-turbo",
    use_safetensors=False,
    device="cpu" if args.offload else "cuda",
)
if args.offload:
    pipeline.enable_model_cpu_offload()
pipeline.enable_flashvdm(topk_mode="merge")
rembg = BackgroundRemover()
args.out.mkdir(parents=True, exist_ok=True)

for path in args.images:
    image = Image.open(path)
    # only run background removal when the image has no real transparency
    if image.mode != "RGBA" or image.getchannel("A").getextrema()[0] == 255:
        image = rembg(image.convert("RGB"))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    mesh = pipeline(
        image=image,
        num_inference_steps=args.steps,
        octree_resolution=args.octree,
        num_chunks=20000,
        generator=torch.manual_seed(args.seed),
        output_type="trimesh",
    )[0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=args.faces)
    out = args.out / f"{path.stem}.glb"
    mesh.export(out)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{path.name} -> {out}  {time.time() - start:.1f}s  peak VRAM {peak:.2f} GiB")
