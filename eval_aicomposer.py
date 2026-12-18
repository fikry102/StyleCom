#!/usr/bin/env python3
"""Multi-GPU inference for StyleCom on the AIComposer-Standard benchmark.

Saves each lossless ``<task_folder>.png`` at the inference resolution (1024 x 1024 by default).
The benchmark protocol resizes outputs to 512 x 512 separately for scoring.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
import torch.multiprocessing as mp
from diffusers.pipelines import FluxPipeline
from tqdm import tqdm

from inference import build_collage_condition
from omini.pipeline.flux_omini import generate, seed_everything

_TASK_PROMPT_RE = re.compile(r"^(\d+)_(.+)$")


def _resolve_task_file(task_dir: Path, primary_name: str, fallback_name: str) -> Path:
    primary = task_dir / primary_name
    if primary.exists():
        return primary
    fallback = task_dir / fallback_name
    if fallback.exists():
        return fallback
    return primary


def _task_sort_key(task_dir: Path) -> tuple[int, str]:
    match = _TASK_PROMPT_RE.match(task_dir.name)
    if match:
        return int(match.group(1)), task_dir.name
    return 10**9, task_dir.name


def _prompt_from_task_dirname(dirname: str) -> str:
    match = _TASK_PROMPT_RE.match(dirname)
    return match.group(2).strip() if match else ""


def _run_worker(
    rank: int,
    world_size: int,
    root: Path,
    output_dir: Path,
    base_model_path: str,
    lora_dir: str,
    checkpoint_step: int,
    steps: int,
    guidance_scale: float,
    size: tuple[int, int],
    bg_mask_threshold: int,
    force_empty_prompt: bool,
    seed: int,
) -> None:
    torch.cuda.set_device(rank)
    pipe = FluxPipeline.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.load_lora_weights(
        str(Path(lora_dir) / str(checkpoint_step)),
        weight_name="default.safetensors",
        adapter_name="default",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    task_dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=_task_sort_key)
    shard = task_dirs[rank::world_size]

    for task_dir in tqdm(shard, desc=f"AIComposer | gpu{rank}", position=rank):
        bg_path = _resolve_task_file(task_dir, "background_image_fix.png", "background_image.png")
        bg_mask_path = _resolve_task_file(task_dir, "background_mask_fix.png", "background_mask.png")
        fg_path = task_dir / "ref_image.png"
        fg_mask_path = task_dir / "ref_mask.png"

        if not (bg_path.is_file() and bg_mask_path.is_file() and fg_path.is_file()):
            print(f"Skipping {task_dir.name}: missing required input files")
            continue

        condition = build_collage_condition(
            foreground_path=str(fg_path),
            background_path=str(bg_path),
            bg_mask_path=str(bg_mask_path),
            fg_mask_path=str(fg_mask_path) if fg_mask_path.is_file() else None,
            size=size,
            crop_fg_to_mask=True,
            bg_mask_threshold=bg_mask_threshold,
        )

        prompt = "" if force_empty_prompt else _prompt_from_task_dirname(task_dir.name)
        seed_everything(seed)
        result_img = generate(
            pipe,
            prompt=prompt,
            conditions=[condition],
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            height=size[1],
            width=size[0],
        ).images[0]

        result_img.save(output_dir / f"{task_dir.name}.png", compress_level=6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-GPU StyleCom inference on the AIComposer-Standard benchmark.")
    parser.add_argument("--base-model", default="black-forest-labs/FLUX.1-dev", help="Base FLUX.1-dev model path or HF repo ID.")
    parser.add_argument("--lora-dir", default="runs/stylecom/ckpt", help="Directory containing step subfolders (e.g. runs/stylecom/<run>/ckpt).")
    parser.add_argument("--checkpoint-step", type=int, default=3000, help="Checkpoint step (loads <lora_dir>/<step>/default.safetensors).")
    parser.add_argument("--root-dir", type=Path, default=Path("AIComposer-benchmark"), help="AIComposer-Standard benchmark directory.")
    parser.add_argument("--output-dir", default="outputs/aicomposer_stylecom", help="Output directory for generated composites.")
    parser.add_argument("--no-output-step-suffix", action="store_true", help="Do not append -<step>step to --output-dir.")
    parser.add_argument("--world-size", type=int, default=8, help="Number of GPUs to use.")
    parser.add_argument("--empty-prompt", action="store_true", help="Disable text prompt conditioning.")
    parser.add_argument(
        "--size", type=int, default=1024,
        help="Square side length in pixels for inference and saved PNGs (default: %(default)s).",
    )
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(
        args.output_dir if args.no_output_step_suffix else f"{args.output_dir.rstrip('/')}-{args.checkpoint_step}step"
    )
    size = (args.size, args.size)

    mp.spawn(
        _run_worker,
        args=(
            args.world_size,
            args.root_dir,
            output_dir,
            args.base_model,
            args.lora_dir,
            args.checkpoint_step,
            args.steps,
            args.guidance_scale,
            size,
            127,
            args.empty_prompt,
            args.seed,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
