#!/usr/bin/env python3
"""Single-image inference script for StyleCom (Collage Prior + FLUX.1-dev LoRA)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers.pipelines import FluxPipeline
from PIL import Image

from omini.pipeline.flux_omini import Condition, generate, seed_everything


def build_collage_condition(
    foreground_path: str,
    background_path: str,
    bg_mask_path: str,
    fg_mask_path: str | None = None,
    size: tuple[int, int] = (512, 512),
    crop_fg_to_mask: bool = False,
    bg_mask_threshold: int = 127,
) -> Condition:
    """Build the collage prior I_col by pasting the foreground cutout into the masked background bbox."""
    fg_img = Image.open(foreground_path).convert("RGB")
    background = Image.open(background_path).convert("RGB").resize(size, Image.LANCZOS)

    fg_mask = None
    if fg_mask_path:
        fg_mask_raw = Image.open(fg_mask_path).convert("L")
        if crop_fg_to_mask:
            fg_bbox = fg_mask_raw.getbbox()
            if fg_bbox is None:
                raise ValueError(f"Empty foreground mask: {fg_mask_path}")
            fg_img = fg_img.crop(fg_bbox)
            fg_mask_raw = fg_mask_raw.crop(fg_bbox)
        fg_mask = fg_mask_raw.resize(size, Image.NEAREST)

    foreground_raw = fg_img.resize(size, Image.LANCZOS)

    bg_mask = Image.open(bg_mask_path).convert("L").resize(size, Image.NEAREST)
    bg_mask = bg_mask.point(lambda x: 255 if x > bg_mask_threshold else 0)

    black_bg = Image.new("RGB", size, (0, 0, 0))
    collage = Image.composite(black_bg, background, bg_mask)

    bbox = bg_mask.getbbox()
    if bbox is not None:
        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        fg_resized = foreground_raw.resize((bw, bh), Image.LANCZOS)
        if fg_mask is not None:
            fg_mask_resized = fg_mask.resize((bw, bh), Image.LANCZOS)
            collage.paste(fg_resized, (bbox[0], bbox[1]), fg_mask_resized)
        else:
            collage.paste(fg_resized, (bbox[0], bbox[1]))

    return Condition(collage, "default", position_delta=[0, 0], position_scale=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StyleCom cross-domain image composition on a single sample.")
    parser.add_argument("--foreground", type=str, required=True, help="Path to the reference foreground image.")
    parser.add_argument("--background", type=str, required=True, help="Path to the stylized background image.")
    parser.add_argument("--bg-mask", type=str, required=True, help="Binary mask specifying the target region on the background.")
    parser.add_argument("--fg-mask", type=str, default=None, help="Optional binary mask for the reference foreground object.")
    parser.add_argument("--crop-fg-to-mask", action="store_true", help="Crop foreground image and mask to the tight bbox of --fg-mask before stitching (used for AIComposer).")
    parser.add_argument("--prompt", type=str, default="", help="Text prompt describing the target composite scene.")
    parser.add_argument("--base-model", type=str, default="black-forest-labs/FLUX.1-dev", help="Base FLUX.1-dev model path or HF repo ID.")
    parser.add_argument("--lora-path", type=str, required=True, help="Directory containing the trained StyleCom LoRA checkpoint.")
    parser.add_argument("--weight-name", type=str, default="default.safetensors", help="LoRA weight filename.")
    parser.add_argument("--output", type=str, default="output.png", help="Output image path.")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28, help="Number of denoising steps.")
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pipe = FluxPipeline.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.load_lora_weights(
        args.lora_path,
        weight_name=args.weight_name,
        adapter_name="default",
    )

    condition = build_collage_condition(
        foreground_path=args.foreground,
        background_path=args.background,
        bg_mask_path=args.bg_mask,
        fg_mask_path=args.fg_mask,
        size=(args.width, args.height),
        crop_fg_to_mask=args.crop_fg_to_mask,
    )

    seed_everything(args.seed)
    result = generate(
        pipe,
        prompt=args.prompt,
        conditions=[condition],
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
    ).images[0]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path)
    print(f"Saved composite image to {out_path}")


if __name__ == "__main__":
    main()
