"""Text -> image with SDXL base 1.0 (CreativeML OpenRAIL++-M), CPU-offloaded to fit a 6GB GPU.

usage: python gen_image.py "prompt" --out out/images/name [--seeds 1 2 3 4] [--negative "..."] [--steps 30]
Writes <out>_<seed>.png for each seed.
"""
import argparse
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline

parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--negative", default="")
parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--cfg", type=float, default=7.0)
parser.add_argument("--size", type=int, default=1024)
args = parser.parse_args()

# the stock SDXL VAE overflows in fp16; this one is a drop-in fix
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
)
pipe.enable_model_cpu_offload()
args.out.parent.mkdir(parents=True, exist_ok=True)

for seed in args.seeds:
    start = time.time()
    image = pipe(
        args.prompt, negative_prompt=args.negative, num_inference_steps=args.steps,
        guidance_scale=args.cfg, width=args.size, height=args.size,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]
    path = args.out.with_name(f"{args.out.name}_{seed}.png")
    image.save(path)
    print(f"{path}  {time.time() - start:.1f}s")
