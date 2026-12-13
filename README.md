# BF-SEC

Inference code for **Evidence-Calibrated Boundary Hypothesis Arbitration for Training-Free Medical Few-Shot Segmentation**. Supports 1-shot and 5-shot binary segmentation on 2D datasets such as ISIC 2017, Kvasir-SEG, EndoVis, and Lung X-ray.

## Install

Use Python 3.10+ with CUDA-enabled PyTorch and torchvision.

```bash
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install 'git+https://github.com/facebookresearch/sam2.git'
```

## Weights

- Download [SAM 2 Hiera-Large](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) to `checkpoints/sam2_hiera_large.pt`. Use the original SAM 2 checkpoint, not SAM 2.1.
- [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2#pretrained-backbones-via-pytorch-hub) loads through PyTorch Hub on first use. For offline inference, pass `--dino-repo` and `--dino-checkpoint` with a local checkout and the `dinov2_vitb14_pretrain.pth` weights.

## Run

The [`datasets/`](datasets/) directory contains empty templates for ISIC 2017, Kvasir-SEG, EndoVis, and Lung X-ray. Put the files in the corresponding folders:

```text
datasets/Kvasir-SEG/
  imagesTr/  support images
  labelsTr/  support masks
  imagesTs/  query images
  labelsTs/  query masks (optional; for evaluation)
```

Match image and mask IDs, with zero for background. For EndoVis, retain the official train/test split. Dataset files are not included or tracked by Git.

```bash
python run.py --dataset-root datasets/Kvasir-SEG \
  --sam2-checkpoint checkpoints/sam2_hiera_large.pt \
  --shots 5 --seed 2026 --evaluate --output outputs/kvasir
```

Change the dataset path and use `--shots 1` for one-shot inference. Replace `--seed` with `--support-id ID ...` to specify support images. Omit `--evaluate` for unlabeled queries. The output contains binary masks and, when evaluated, foreground IoU. `inference.json` contains the settings used by this release.
