# StyleCom

Official code for our ACM MM 2026 paper **[StyleCom: Taming Style Transfer and Collage Prior for Training-Based Cross-Domain Image Composition](https://dl.acm.org/doi/10.1145/3767308.3835612)**.

**Quantitative & qualitative metric evaluation:** Code for evaluating the benchmark metrics (CSD, CLIP-T, DINO-fg, SSIM-bg, LPIPS-bg) is released in the [StyleCom-Eval repository](https://github.com/lclichen/StyleCom-Eval).

---

### Journal Version

**December 19, 2026.** We submitted the extended journal version of StyleCom (*StyleCom: Cross-Domain Image Composition via Paired Style-Transfer Supervision and Collage Prior*) to *IEEE Transactions on Image Processing* (TIP). Relative to the ACM MM 2026 paper, the journal manuscript integrates the AIComposer benchmark into the main evaluation alongside TF-ICON, adds qualitative comparisons with Magic Insert, justifies the choice of TeleStyle against alternative stylization methods, diagnoses a bounding-box CSD evaluation bias, and expands the analysis of dataset curation and model behavior.

### ACM MM 2026 Acceptance

🎉 On **July 9, 2026**, our paper was accepted to **ACM MM 2026** (the 34th ACM International Conference on Multimedia): [ACM Digital Library](https://dl.acm.org/doi/10.1145/3767308.3835612).

### ACM MM 2026 Submission

On **April 1, 2026**, we completed our submission of StyleCom to ACM MM 2026.

---

<p align="center">
  <a href="assets/StyleCom_DiT.pdf">
    <img src="assets/StyleCom_DiT.png" alt="StyleCom DiT architecture" width="100%"/>
  </a>
</p>

## Overview

StyleCom formulates training-based cross-domain image composition on top of **FLUX.1-dev** with lightweight **LoRA** adaptation and a **Collage Prior** ($`I_{\text{col}}`$). Given a photorealistic foreground cutout $`\tilde{I}_f`$, a stylized background $`I_b`$ masked at the target bounding box $`B`$, and a scene caption $`c_{\text{text}}`$, StyleCom stitches $`\tilde{I}_f`$ into $`I_b`$ to construct $`I_{\text{col}}`$, encodes it into conditioning tokens $`z_b`$ via the frozen VAE encoder, and jointly processes $`[c_{\text{text}}, z_b, z_t]`$ through DiT blocks to synthesize a style-consistent composite.

## Repository Structure

```text
StyleCom/
├── omini/
│   ├── pipeline/
│   │   └── flux_omini.py                  # Multi-condition FLUX DiT attention & inference pipeline
│   └── train_flux/
│       ├── trainer.py                     # Lightning + LoRA flow-matching trainer
│       └── train_stylecom.py              # StyleCom dataset (Collage Prior + prompt) & training entry
├── train/
│   ├── config/
│   │   └── stylecom.yaml                  # Training config (LoRA r=8, Prodigy, OpenImages-Style-600k)
│   └── script/
│       └── train_stylecom.sh              # Multi-GPU Accelerate launch script
├── scripts/
│   └── prepare_aicomposer_standard.py     # Square-crop preprocessing for AIComposer-Standard
├── inference.py                           # Single-image inference CLI
├── eval_tficon.py                         # Multi-GPU inference on the TF-ICON benchmark
├── eval_aicomposer.py                     # Multi-GPU inference on the AIComposer-Standard benchmark
├── assets/                                # Architecture diagram
├── requirements.txt
└── LICENSE
```

## Installation

```bash
conda create -n stylecom python=3.10 -y
conda activate stylecom

# Install PyTorch matching your CUDA version, then project dependencies:
pip install -r requirements.txt
```

## OpenImages-Style-600k Dataset

StyleCom introduces **OpenImages-Style-600k** ([ModelScope](https://modelscope.cn/datasets/fikry102/open-images-style600k)), a large-scale dataset for training-based cross-domain image composition. Starting from OpenImages instance-segmentation images, we retain 255 standalone object categories (4%–30% mask area, capped at 1,000 images per category) and stylize each source image into 5 styles from Style30k using **TeleStyle**, followed by **DINOv2** similarity filtering ($\ge 0.21$):

- 96,061 retained source images (from 96,079 initial sources) paired with 141,019 instance masks;
- 500 diverse visual styles;
- 461,330 quality-filtered stylized composition targets (96.03% retention);
- approximately 557k images in total, with offline **BLIP-2** (`blip2-flan-t5-xl`) scene captions for on-the-fly triplet sampling.

Download and extract the dataset into `./datasets/open-images-style600k` (or update `train.dataset.data_root` in `train/config/stylecom.yaml`):

```bash
pip install modelscope
modelscope download --dataset fikry102/open-images-style600k \
  --local_dir ./datasets/open-images-style600k

cd ./datasets/open-images-style600k
tar -xf final_images_512.tar
tar -xf final_masks_512.tar
tar -xf open-images-style500.tar
```

After extraction, the directory layout should look like:

```text
datasets/open-images-style600k/
├── final_images_512/          # Source RGB images ({image_id}.jpg)
├── final_masks_512/           # Binary instance masks ({image_id}_{object_id}_{mask_id}.png)
├── open-images-style500/      # Stylized target images (<style_id>/{image_id}.jpg)
├── pairs_final.json           # Mapping from source image filename to available style IDs
├── final_mask_valid.txt       # Filtered list of valid mask filenames
└── content_prompts.json       # Offline BLIP-2 captions keyed by source image filename
```

## Training

StyleCom fine-tunes FLUX.1-dev DiT blocks via LoRA ($r=8$, $\alpha=8$) at $512 \times 512$ resolution for 3,000 steps using Prodigy (`lr=1`, `weight_decay=0.01`, `drop_text_prob=0.1`, per-GPU batch size 48 across 8 GPUs, global batch size 384, seed 42).

1. Configure `flux_path` (Hugging Face ID `black-forest-labs/FLUX.1-dev` or local path) and `train.dataset.data_root` in `train/config/stylecom.yaml`.
2. Launch distributed training with Accelerate:

```bash
# Default: 8 GPUs
bash train/script/train_stylecom.sh

# Custom GPU selection / config
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_PROCESSES=4 \
  bash train/script/train_stylecom.sh train/config/stylecom.yaml
```

Checkpoints and periodic validation preview grids are saved under `runs/stylecom/<timestamp>/`.

## Inference

StyleCom uses the 3,000-step LoRA checkpoint with 28 denoising steps, guidance scale `3.5`, and seed `42`. It generates composites at **512 × 512 on TF-ICON** and **1024 × 1024 on AIComposer-Standard** without image inversion or test-time optimization.

In the commands below, replace `<timestamp>` with your training run's directory name.

### Single Image

```bash
python inference.py \
  --foreground path/to/fg.jpg \
  --fg-mask path/to/fg_mask.png \
  --background path/to/bg.png \
  --bg-mask path/to/mask_bg_fg_fix.png \
  --prompt "A glass bowl with a cake and raspberries." \
  --lora-path "runs/stylecom/<timestamp>/ckpt/3000" \
  --output output.png
```

### TF-ICON Benchmark

Run multi-GPU inference on the TF-ICON benchmark (outputs `{Split}_{idx}.png` directly compatible with [StyleCom-Eval](https://github.com/lclichen/StyleCom-Eval)):

```bash
python eval_tficon.py \
  --root-dir "TF-ICON Test Benchmark" \
  --lora-dir "runs/stylecom/<timestamp>/ckpt" \
  --checkpoint-step 3000 \
  --output-dir outputs/tficon_stylecom \
  --world-size 8
```

### AIComposer-Standard Benchmark

To reproduce the reported results, put only the 272 AIComposer cases that do not overlap with TF-ICON in `AIComposer-benchmark/`. Both scripts process every case directory in this folder.

First, crop each background and its mask to the largest square that fits the image, maximizing coverage of the annotated box.

```bash
python scripts/prepare_aicomposer_standard.py --root AIComposer-benchmark
```

Check that preprocessing reports `Cases written: 272` and zero skipped cases. Then run StyleCom at **1024 × 1024** (the default).

```bash
python eval_aicomposer.py \
  --root-dir AIComposer-benchmark \
  --lora-dir "runs/stylecom/<timestamp>/ckpt" \
  --checkpoint-step 3000 \
  --output-dir outputs/aicomposer_stylecom \
  --size 1024 \
  --world-size 8
```

`eval_aicomposer.py` saves PNGs at the inference resolution. For the reported metrics, we resized all methods' outputs to **512 × 512** as needed before scoring. Perform this resize in the evaluation step. Passing `--size 512` changes the inference resolution itself.

## Main Results

Quantitative comparison on the **TF-ICON** benchmark (95 cross-domain samples across Cartoon, Painting, and Sketch):

| Method | CSD ↑ | CLIP-T ↑ | DINO-fg ↑ | SSIM-bg ↑ | LPIPS-bg ↓ |
|---|---:|---:|---:|---:|---:|
| TF-ICON | 0.4251 | 0.3285 | 0.8768 | 0.8347 | 0.1651 |
| TALE | 0.5013 | 0.3287 | 0.8645 | 0.8561 | 0.1046 |
| Insert Anything | 0.3144 | 0.3311 | **0.9134** | **0.9825** | 0.0432 |
| AIComposer (w/o prompt) | 0.4586 | 0.3176 | 0.8977 | 0.9464 | 0.0649 |
| AIComposer | 0.4777 | 0.3223 | 0.8990 | 0.9464 | 0.0646 |
| **StyleCom (Ours)** | **0.5143** | **0.3338** | 0.9075 | 0.9533 | **0.0418** |

StyleCom also receives **47.6%** of human-preference votes in our user study (outperforming all prior methods) and leads prior cross-domain methods in DINO-fg (`0.9164`), SSIM-bg (`0.9568`), and LPIPS-bg (`0.0565`) on **AIComposer-Standard**.

## Evaluation

Metric evaluation scripts (**CSD**, **CLIP-T**, **DINO-fg**, **SSIM-bg**, **LPIPS-bg**) and TF-ICON benchmark manifests are hosted in [StyleCom-Eval](https://github.com/lclichen/StyleCom-Eval).

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{lyu2026stylecom,
  title={StyleCom: Taming Style Transfer and Collage Prior for Training-Based Cross-Domain Image Composition},
  author={Lyu, Qiang and Yang, Tao and Wu, Kunze and Li, Yuheng and Liao, Yuanjun and Qiu, Zeyu and Shi, Haolin and Gong, Yuning and Si, Jianlou and Chen, Fangda and others},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={7410--7419},
  year={2026}
}
```

## Acknowledgments

This codebase is built on top of [OminiControl](https://github.com/Yuanshi9815/OminiControl) and [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). Benchmark evaluation follows [TF-ICON](https://github.com/Shilin-LU/TF-ICON) and [AIComposer](https://github.com/sherlhw/AIComposer).

## Star History

<a href="https://www.star-history.com/?repos=fikry102%2Fstylecom&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=fikry102/stylecom&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=fikry102/stylecom&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=fikry102/stylecom&type=date&legend=top-left" />
 </picture>
</a>
