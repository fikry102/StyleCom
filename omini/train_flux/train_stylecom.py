import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

from .trainer import OminiModel, get_config, train
from ..pipeline.flux_omini import Condition, generate


def _normalize_image_id(name):
    return Path(name).stem


def _resolve_image_path(root, image_id):
    root = Path(root)
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = root / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _build_preview_indices(dataset_length, preview_count):
    if dataset_length <= 0:
        return []
    preview_count = max(1, min(preview_count, dataset_length))
    if preview_count == 1:
        return [0]

    last_index = dataset_length - 1
    return sorted(
        {
            min(last_index, round(last_index * idx / (preview_count - 1)))
            for idx in range(preview_count)
        }
    )


def _make_labeled_tile(image, label, tile_size, font):
    image = image.convert("RGB").resize(tile_size, Image.LANCZOS)
    return image


def _make_preview_grid(rows, tile_size):
    if not rows:
        raise ValueError("rows must not be empty")

    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()

    try:
        small_font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        small_font = ImageFont.load_default()

    columns = ["bg(stitch)", "composition", "target"]
    tile_width, tile_height = tile_size
    header_height = 40
    prompt_bar_height = 28
    row_height = tile_height + prompt_bar_height
    grid_width = len(columns) * tile_width
    grid_height = header_height + len(rows) * row_height

    canvas = Image.new("RGB", (grid_width, grid_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, grid_width, header_height), fill=(225, 225, 225))

    for col_idx, column_name in enumerate(columns):
        x = col_idx * tile_width + 12
        draw.text((x, 8), column_name, fill=(20, 20, 20), font=font)

    for row_idx, row in enumerate(rows):
        y = header_height + row_idx * row_height

        prompt_text = row.get("prompt", "")
        if prompt_text:
            label = f'"{prompt_text}"'
            max_chars = grid_width // 8
            if len(label) > max_chars:
                label = label[: max_chars - 3] + "..."
        else:
            label = "(no prompt)"
        draw.rectangle((0, y, grid_width, y + prompt_bar_height), fill=(245, 240, 230))
        draw.text((12, y + 4), label, fill=(80, 80, 80), font=small_font)

        img_y = y + prompt_bar_height
        draw.rectangle((0, img_y, grid_width, img_y + tile_height), outline=(230, 230, 230))

        tiles = [
            _make_labeled_tile(row["background"], None, tile_size, font),
            _make_labeled_tile(row["composition"], None, tile_size, font),
            _make_labeled_tile(row["target"], None, tile_size, font),
        ]
        for col_idx, tile in enumerate(tiles):
            x = col_idx * tile_width
            canvas.paste(tile, (x, img_y))

    return canvas


class CrossDomainCompositionStyle600kDataset(Dataset):
    def __init__(
        self,
        data_root,
        condition_size=(512, 512),
        target_size=(512, 512),
        drop_text_prob: float = 0.1,
        drop_image_prob: float = 0.1,
        position_scale=1.0,
        pairs_file="pairs.json",
        mask_list_file=None,
        original_root="final_images_512",
        mask_root="final_masks_512",
        stylized_root="open-images-style500",
        cache_file=".dataset_index_style600k.json",
        stitch_prior=True,
        content_prompts_file=None,
    ):
        self.data_root = Path(data_root)
        self.condition_size = tuple(condition_size)
        self.target_size = tuple(target_size)
        self.drop_text_prob = drop_text_prob
        self.drop_image_prob = drop_image_prob
        self.position_scale = position_scale
        self.stitch_prior = stitch_prior

        self.original_dir = self.data_root / original_root
        self.mask_dir = self.data_root / mask_root
        self.stylized_dir = self.data_root / stylized_root
        self.pairs_path = self.data_root / pairs_file
        self.mask_list_path = self.data_root / mask_list_file if mask_list_file else None
        self.cache_file = self.data_root / cache_file

        if not self.original_dir.exists():
            raise ValueError(f"Directory {self.original_dir} does not exist")
        if not self.mask_dir.exists():
            raise ValueError(f"Directory {self.mask_dir} does not exist")
        if not self.stylized_dir.exists():
            raise ValueError(f"Directory {self.stylized_dir} does not exist")
        if not self.pairs_path.exists():
            raise ValueError(f"Pairs file {self.pairs_path} does not exist")
        if self.mask_list_path is not None and not self.mask_list_path.exists():
            raise ValueError(f"Mask list file {self.mask_list_path} does not exist")

        self.image_pairs = self._load_pairs()
        self.content_prompts = self._load_content_prompts(content_prompts_file)
        self.samples = self._build_index()
        self.to_tensor = T.ToTensor()

        print(
            f"Found {len(self.samples)} valid mask samples for {len(self.image_pairs)} paired source images"
        )
        print(f"  stitch_prior={self.stitch_prior}")
        print(f"  content_prompts loaded: {len(self.content_prompts)} entries")

    def _load_content_prompts(self, content_prompts_file):
        if content_prompts_file is None:
            return {}

        prompts_path = self.data_root / content_prompts_file
        if not prompts_path.exists():
            print(f"Warning: content_prompts_file {prompts_path} not found, using empty prompts")
            return {}

        print(f"Loading content prompts from {prompts_path}")
        with open(prompts_path, "r") as f:
            raw = json.load(f)

        prompts = {}
        for filename, prompt in raw.items():
            image_id = _normalize_image_id(filename)
            prompts[image_id] = prompt
        return prompts

    def _load_pairs(self):
        print(f"Loading pairs from {self.pairs_path}")
        with open(self.pairs_path, "r") as f:
            raw_pairs = json.load(f)

        normalized_pairs = {}
        for image_name, style_names in raw_pairs.items():
            image_id = _normalize_image_id(image_name)
            style_ids = sorted({_normalize_image_id(style_name) for style_name in style_names})
            if style_ids:
                normalized_pairs[image_id] = style_ids
        return normalized_pairs

    def _cache_signature(self):
        stat = self.pairs_path.stat()
        mask_list_signature = None
        if self.mask_list_path is not None:
            mask_stat = self.mask_list_path.stat()
            mask_list_signature = {
                "mask_list_file": str(self.mask_list_path.relative_to(self.data_root)),
                "mask_list_mtime_ns": mask_stat.st_mtime_ns,
                "mask_list_size": mask_stat.st_size,
            }
        return {
            "pairs_file": str(self.pairs_path.relative_to(self.data_root)),
            "pairs_mtime_ns": stat.st_mtime_ns,
            "pairs_size": stat.st_size,
            "mask_list": mask_list_signature,
            "original_root": str(self.original_dir.relative_to(self.data_root)),
            "mask_root": str(self.mask_dir.relative_to(self.data_root)),
            "stylized_root": str(self.stylized_dir.relative_to(self.data_root)),
        }

    def _resolve_mask_files(self):
        if self.mask_list_path is None:
            return sorted(self.mask_dir.glob("*.png"))

        mask_files = []
        missing = 0
        with open(self.mask_list_path, "r") as f:
            for line in f:
                mask_name = line.strip()
                if not mask_name:
                    continue

                mask_path = self.mask_dir / mask_name
                if mask_path.exists():
                    mask_files.append(mask_path)
                else:
                    missing += 1

        if missing > 0:
            print(f"Warning: {missing} mask paths listed in {self.mask_list_path} do not exist")

        return mask_files

    def _load_cached_index(self):
        if not self.cache_file.exists():
            return None

        try:
            with open(self.cache_file, "r") as f:
                cached = json.load(f)
        except Exception:
            return None

        if cached.get("signature") != self._cache_signature():
            return None

        samples = cached.get("samples")
        if not isinstance(samples, list):
            return None
        return samples

    def _build_style_lookup(self):
        referenced_styles = sorted(
            {style_id for style_ids in self.image_pairs.values() for style_id in style_ids}
        )
        style_image_ids = {}
        print(f"  Building stylized lookup for {len(referenced_styles)} styles...")
        for style_id in referenced_styles:
            style_path = self.stylized_dir / style_id
            if not style_path.exists() or not style_path.is_dir():
                continue

            image_ids = {
                Path(file_name).stem
                for file_name in os.listdir(style_path)
                if file_name.lower().endswith((".jpg", ".jpeg", ".png"))
            }
            if image_ids:
                style_image_ids[style_id] = image_ids
        return style_image_ids

    def _build_index(self):
        cached_samples = self._load_cached_index()
        if cached_samples is not None:
            print(f"Loading cached index from {self.cache_file}")
            return cached_samples

        print("Building style600k dataset index (this may take a while)...")

        original_ids = {
            Path(file_name).stem
            for file_name in os.listdir(self.original_dir)
            if file_name.lower().endswith((".jpg", ".jpeg", ".png"))
        }
        style_image_ids = self._build_style_lookup()

        print(f"  Found {len(original_ids)} original images")
        print(f"  Found {len(style_image_ids)} stylized style directories with data")

        samples = []
        mask_files = self._resolve_mask_files()
        print(f"  Candidate masks: {len(mask_files)}")
        for index, mask_path in enumerate(mask_files):
            if index % 10000 == 0:
                print(f"  Processed {index}/{len(mask_files)} masks...")

            image_id = mask_path.stem.split("_")[0]
            if image_id not in original_ids:
                continue

            candidate_styles = self.image_pairs.get(image_id)
            if not candidate_styles:
                continue

            available_styles = [
                style_id
                for style_id in candidate_styles
                if image_id in style_image_ids.get(style_id, set())
            ]
            if not available_styles:
                continue

            samples.append(
                {
                    "image_id": image_id,
                    "mask_path": str(mask_path.relative_to(self.data_root)),
                    "style_ids": available_styles,
                }
            )

        print(f"  Found {len(samples)} valid mask samples")
        with open(self.cache_file, "w") as f:
            json.dump({"signature": self._cache_signature(), "samples": samples}, f)
        print(f"Cached index to {self.cache_file}")

        return samples

    def __len__(self):
        return len(self.samples)

    def _get_bbox_from_mask(self, mask):
        bbox = mask.getbbox()
        if bbox is None:
            width, height = mask.size
            return (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
        return bbox

    def _create_masked_background(self, image, bbox):
        black = Image.new("RGB", image.size, (0, 0, 0))
        rect_mask = Image.new("L", image.size, 0)
        rect_mask.paste(255, bbox)
        return Image.composite(black, image, rect_mask)

    def _create_stitch_background(self, stylized_img, original_img, mask, bbox):
        bg = stylized_img.copy()

        draw = ImageDraw.Draw(bg)
        draw.rectangle(bbox, fill=(0, 0, 0))

        mask_crop = mask.crop(bbox)
        original_crop = original_img.crop(bbox)
        bg.paste(original_crop, (bbox[0], bbox[1]), mask_crop)

        return bg

    def _choose_style_id(self, sample, deterministic=False):
        style_ids = sample["style_ids"]
        if deterministic:
            return style_ids[0]
        return random.choice(style_ids)

    def _load_sample_images(self, sample, deterministic=False):
        image_id = sample["image_id"]
        mask_path = self.data_root / sample["mask_path"]
        style_id = self._choose_style_id(sample, deterministic=deterministic)

        original_path = _resolve_image_path(self.original_dir, image_id)
        stylized_path = _resolve_image_path(self.stylized_dir / style_id, image_id)
        if original_path is None:
            raise FileNotFoundError(f"Original image not found for {image_id}")
        if stylized_path is None:
            raise FileNotFoundError(
                f"Stylized image not found for image_id={image_id}, style_id={style_id}"
            )

        original_img = Image.open(original_path).convert("RGB")
        stylized_img = Image.open(stylized_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        return image_id, style_id, original_img, stylized_img, mask

    def _prepare_sample(self, sample, deterministic=False, apply_dropout=True):
        image_id, style_id, original_img, stylized_img, mask = self._load_sample_images(
            sample,
            deterministic=deterministic,
        )

        original_img = original_img.resize(self.target_size, Image.LANCZOS)
        stylized_img = stylized_img.resize(self.target_size, Image.LANCZOS)
        mask = mask.resize(self.target_size, Image.NEAREST)

        bbox = self._get_bbox_from_mask(mask)

        if self.stitch_prior:
            background = self._create_stitch_background(
                stylized_img, original_img, mask, bbox
            )
        else:
            background = self._create_masked_background(stylized_img, bbox)

        background = background.resize(self.condition_size, Image.LANCZOS)

        prompt = self.content_prompts.get(image_id, "")

        return {
            "image_id": image_id,
            "style_id": style_id,
            "target": stylized_img,
            "background": background,
            "prompt": prompt,
        }

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prepared = self._prepare_sample(sample, deterministic=False, apply_dropout=True)

        prompt = prepared["prompt"]
        if prompt and random.random() < self.drop_text_prob:
            prompt = ""

        return {
            "image": self.to_tensor(prepared["target"]),
            "condition_0": self.to_tensor(prepared["background"]),
            "condition_type_0": "background",
            "position_delta_0": np.array([0, 0]),
            "description": prompt,
            "position_scale_0": self.position_scale,
            "meta_image_id": prepared["image_id"],
            "meta_style_id": prepared["style_id"],
        }

    def get_preview_sample(self, idx=0):
        sample = self.samples[idx % len(self.samples)]
        prepared = self._prepare_sample(sample, deterministic=True, apply_dropout=False)

        return {
            "index": idx % len(self.samples),
            **prepared,
        }


@torch.no_grad()
def test_function(model, save_path, file_name):
    dataset_config = model.training_config["dataset"]
    position_scale = dataset_config.get("position_scale", 1.0)
    preview_cases = dataset_config.get("preview_cases", 4)

    if not hasattr(model, "_style600k_preview_dataset"):
        model._style600k_preview_dataset = CrossDomainCompositionStyle600kDataset(
            data_root=dataset_config["data_root"],
            condition_size=dataset_config["condition_size"],
            target_size=dataset_config["target_size"],
            drop_text_prob=dataset_config.get("drop_text_prob", 0.0),
            drop_image_prob=0.0,
            position_scale=position_scale,
            pairs_file=dataset_config.get("pairs_file", "pairs.json"),
            mask_list_file=dataset_config.get("mask_list_file", None),
            original_root=dataset_config.get("original_root", "final_images_512"),
            mask_root=dataset_config.get("mask_root", "final_masks_512"),
            stylized_root=dataset_config.get("stylized_root", "open-images-style500"),
            cache_file=dataset_config.get("cache_file", ".dataset_index_style600k.json"),
            stitch_prior=dataset_config.get("stitch_prior", True),
            content_prompts_file=dataset_config.get("content_prompts_file", None),
        )

    if not hasattr(model, "_style600k_preview_indices"):
        model._style600k_preview_indices = _build_preview_indices(
            len(model._style600k_preview_dataset),
            preview_cases,
        )

    preview_rows = []
    os.makedirs(save_path, exist_ok=True)

    for preview_index in model._style600k_preview_indices:
        preview = model._style600k_preview_dataset.get_preview_sample(preview_index)

        condition_bg = Condition(
            preview["background"],
            model.adapter_names[2],
            [0, 0],
            position_scale,
        )

        prompt = preview.get("prompt", "")

        generator = torch.Generator(device=model.device)
        generator.manual_seed(42)

        res = generate(
            model.flux_pipe,
            prompt=prompt,
            conditions=[condition_bg],
            height=dataset_config["target_size"][1],
            width=dataset_config["target_size"][0],
            generator=generator,
            model_config=model.model_config,
            kv_cache=model.model_config.get("independent_condition", False),
        )

        preview_rows.append(
            {
                **preview,
                "composition": res.images[0].convert("RGB"),
            }
        )

    grid = _make_preview_grid(
        preview_rows,
        tuple(dataset_config["target_size"]),
    )
    grid.save(os.path.join(save_path, f"{file_name}_preview_grid.jpg"))

    with open(os.path.join(save_path, f"{file_name}_preview_grid.txt"), "w") as f:
        for row in preview_rows:
            f.write(
                f"index={row['index']} image_id={row['image_id']} style_id={row['style_id']}"
                f" prompt=\"{row.get('prompt', '')}\"\n"
            )


def main():
    config = get_config()
    training_config = config["train"]
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    dataset = CrossDomainCompositionStyle600kDataset(
        data_root=training_config["dataset"]["data_root"],
        condition_size=training_config["dataset"]["condition_size"],
        target_size=training_config["dataset"]["target_size"],
        drop_text_prob=training_config["dataset"].get("drop_text_prob", 0.1),
        drop_image_prob=training_config["dataset"].get("drop_image_prob", 0.1),
        position_scale=training_config["dataset"].get("position_scale", 1.0),
        pairs_file=training_config["dataset"].get("pairs_file", "pairs.json"),
        mask_list_file=training_config["dataset"].get("mask_list_file", None),
        original_root=training_config["dataset"].get("original_root", "final_images_512"),
        mask_root=training_config["dataset"].get("mask_root", "final_masks_512"),
        stylized_root=training_config["dataset"].get("stylized_root", "open-images-style500"),
        cache_file=training_config["dataset"].get("cache_file", ".dataset_index_style600k.json"),
        stitch_prior=training_config["dataset"].get("stitch_prior", True),
        content_prompts_file=training_config["dataset"].get("content_prompts_file", None),
    )

    cond_n = 1
    trainable_model = OminiModel(
        flux_pipe_id=config["flux_path"],
        lora_config=training_config["lora_config"],
        device="cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        adapter_names=[None, None, *["default"] * cond_n],
    )

    trainable_model._style600k_preview_dataset = dataset

    train(dataset, trainable_model, config, test_function)


if __name__ == "__main__":
    main()
