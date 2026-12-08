#!/usr/bin/env python3
"""Multi-GPU inference for StyleCom on the TF-ICON cross-domain composition benchmark.

Outputs lossless PNGs named ``{style}_{case_key}.png`` (compatible with StyleCom-Eval).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from dataclasses import dataclass

import torch
import torch.multiprocessing as mp
from diffusers.pipelines import FluxPipeline
from tqdm import tqdm

from inference import build_collage_condition
from omini.pipeline.flux_omini import generate, seed_everything

_PREFIX_PROMPT = re.compile(r"^(\d+)\s+(.+)$")


@dataclass
class _Case:
    dirname: str
    case_key: str
    text_prompt: str


def _list_cases_for_style(style_dir: str, layout: str) -> list[_Case]:
    if not os.path.isdir(style_dir):
        return []

    if layout == "digit":
        names = [d for d in os.listdir(style_dir) if os.path.isdir(os.path.join(style_dir, d))]
        digit_names = sorted((d for d in names if d.isdigit()), key=int)
        return [_Case(dirname=d, case_key=f"{int(d):04d}", text_prompt="") for d in digit_names]

    if layout == "prefix_prompt":
        cases: list[_Case] = []
        for d in os.listdir(style_dir):
            path = os.path.join(style_dir, d)
            if not os.path.isdir(path):
                continue
            match = _PREFIX_PROMPT.match(d)
            if not match:
                continue
            idx, rest = match.group(1), match.group(2).strip()
            cases.append(_Case(dirname=d, case_key=idx, text_prompt=rest))
        cases.sort(key=lambda c: int(c.case_key))
        return cases

    raise ValueError(f"Unknown layout: {layout!r} (expected 'prefix_prompt' or 'digit')")


def _run_tficon_worker(
    rank: int,
    world_size: int,
    root_dir: str,
    output_dir: str,
    styles: list[str],
    base_model_path: str,
    lora_dir: str,
    checkpoint_step: int,
    case_layout: str,
    force_empty_prompt: bool,
    seed: int,
    steps: int,
    guidance_scale: float,
) -> None:
    torch.cuda.set_device(rank)
    pipe = FluxPipeline.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.load_lora_weights(
        os.path.join(lora_dir, str(checkpoint_step)),
        weight_name="default.safetensors",
        adapter_name="default",
    )

    os.makedirs(output_dir, exist_ok=True)
    for style in styles:
        style_dir = os.path.join(root_dir, style)
        cases = _list_cases_for_style(style_dir, case_layout)
        shard = cases[rank::world_size]
        for case in tqdm(shard, desc=f"{style} | gpu{rank}", position=rank):
            case_dir = os.path.join(style_dir, case.dirname)
            bg_candidates = sorted(glob.glob(os.path.join(case_dir, "bg*.png")))
            fg_candidates = sorted(glob.glob(os.path.join(case_dir, "fg*.jpg")))
            fg_mask_candidates = sorted(glob.glob(os.path.join(case_dir, "fg*_mask.png")))
            bg_mask_path = os.path.join(case_dir, "mask_bg_fg_fix.png")

            if not bg_candidates or not fg_candidates or not os.path.isfile(bg_mask_path):
                print(f"Skipping {style}/{case.dirname}: missing bg, fg, or mask_bg_fg_fix.png")
                continue

            condition = build_collage_condition(
                foreground_path=fg_candidates[0],
                background_path=bg_candidates[0],
                bg_mask_path=bg_mask_path,
                fg_mask_path=fg_mask_candidates[0] if fg_mask_candidates else None,
                size=(512, 512),
            )

            prompt = "" if force_empty_prompt else case.text_prompt
            seed_everything(seed)
            result_img = generate(
                pipe,
                prompt=prompt,
                conditions=[condition],
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=512,
                width=512,
            ).images[0]

            out_name = f"{style}_{case.case_key}.png"
            result_img.save(os.path.join(output_dir, out_name), compress_level=6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-GPU StyleCom inference on the TF-ICON benchmark.")
    parser.add_argument("--base-model", default="black-forest-labs/FLUX.1-dev", help="Base FLUX.1-dev model path or HF repo ID.")
    parser.add_argument("--lora-dir", default="runs/stylecom/ckpt", help="Directory containing step subfolders (e.g. runs/stylecom/<run>/ckpt).")
    parser.add_argument("--checkpoint-step", type=int, default=3000, help="Checkpoint step (loads <lora_dir>/<step>/default.safetensors).")
    parser.add_argument("--root-dir", default="TF-ICON Test Benchmark", help="TF-ICON benchmark root directory.")
    parser.add_argument("--case-layout", choices=("prefix_prompt", "digit"), default="prefix_prompt", help="Folder naming layout inside each split.")
    parser.add_argument("--empty-prompt", action="store_true", help="Disable text prompt conditioning.")
    parser.add_argument("--output-dir", default="outputs/tficon_stylecom", help="Output directory for generated composites.")
    parser.add_argument("--no-output-step-suffix", action="store_true", help="Do not append -<step>step to --output-dir.")
    parser.add_argument("--world-size", type=int, default=8, help="Number of GPUs to use.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.no_output_step_suffix else f"{args.output_dir.rstrip(os.sep)}-{args.checkpoint_step}step"
    styles = ["Real-Cartoon", "Real-Painting", "Real-Sketch"]

    mp.spawn(
        _run_tficon_worker,
        args=(
            args.world_size,
            args.root_dir,
            output_dir,
            styles,
            args.base_model,
            args.lora_dir,
            args.checkpoint_step,
            args.case_layout,
            args.empty_prompt,
            args.seed,
            args.steps,
            args.guidance_scale,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
