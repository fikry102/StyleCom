from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def find_best_square_from_mask(mask_img: Image.Image, threshold: int = 127) -> tuple[int, int, int]:
    gray = np.array(mask_img.convert("L"), dtype=np.uint8)
    binary = (gray > threshold).astype(np.uint8)

    height, width = binary.shape
    side = min(width, height)

    if width == side and height == side:
        return 0, 0, side

    integral = np.pad(binary, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    window_sums = (
        integral[side:, side:]
        - integral[:-side, side:]
        - integral[side:, :-side]
        + integral[:-side, :-side]
    )

    max_sum = window_sums.max()
    ys, xs = np.where(window_sums == max_sum)

    if binary.any():
        nonzero_y, nonzero_x = np.where(binary > 0)
        target_cx = float(nonzero_x.mean())
        target_cy = float(nonzero_y.mean())
    else:
        target_cx = (width - 1) / 2.0
        target_cy = (height - 1) / 2.0

    best_index = 0
    best_dist = None
    half = (side - 1) / 2.0
    for idx, (y, x) in enumerate(zip(ys, xs)):
        cx = x + half
        cy = y + half
        dist = (cx - target_cx) ** 2 + (cy - target_cy) ** 2
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_index = idx

    x0 = int(xs[best_index])
    y0 = int(ys[best_index])
    return x0, y0, side


def crop_and_save(src_path: Path, dst_path: Path, box: tuple[int, int, int, int]) -> None:
    img = Image.open(src_path)
    cropped = img.crop(box)
    cropped.save(dst_path)


def process_case(case_dir: Path, threshold: int) -> bool:
    background_image = case_dir / "background_image.png"
    background_mask = case_dir / "background_mask.png"
    blend_image = case_dir / "blend_image.png"

    if not (background_image.exists() and background_mask.exists() and blend_image.exists()):
        return False

    mask_img = Image.open(background_mask)
    width, height = mask_img.size
    x0, y0, side = find_best_square_from_mask(mask_img, threshold=threshold)
    box = (x0, y0, x0 + side, y0 + side)

    crop_and_save(background_image, case_dir / "background_image_fix.png", box)
    crop_and_save(background_mask, case_dir / "background_mask_fix.png", box)
    crop_and_save(blend_image, case_dir / "blend_image_fix.png", box)

    print(
        f"[{case_dir.name}] original={width}x{height}, side={side}, "
        f"box=({x0},{y0},{x0 + side},{y0 + side})"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop AIComposer benchmark triplets into best square using background_mask coverage."
    )
    parser.add_argument("--root", type=Path, default=Path("AIComposer-benchmark"))
    parser.add_argument("--threshold", type=int, default=127)
    args = parser.parse_args()

    root = args.root
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    total = 0
    written = 0
    skipped = 0

    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        total += 1
        ok = process_case(case_dir, threshold=args.threshold)
        if ok:
            written += 1
        else:
            skipped += 1

    print(f"Cases scanned: {total}")
    print(f"Cases written: {written}")
    print(f"Cases skipped (missing one of 3 files): {skipped}")


if __name__ == "__main__":
    main()