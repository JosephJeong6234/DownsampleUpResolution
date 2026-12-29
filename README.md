# PCA Super-Resolution Image Reconstruction (CNN-Based Restoration of PCA-Compressed Images)

Companion code for the AAIML2027 paper: CNN-Based Restoration of PCA-Compressed Images


A lightweight (~5M parameter) PyTorch CNN autoencoder built to restore high-frequency texture and structural detail from Principal Component Analysis (PCA) compressed images. Designed for low-latency inference on resource-constrained hardware such as mobile AR/VR devices, embedded systems, and remote sensing pipelines.

## Overview

PCA image compression reduces storage and bandwidth overhead by projecting image data onto top principal components, which introduces macro-level color banding and truncates high-frequency spatial detail. Standard super-resolution models trained on Gaussian blur or bicubic downsampling often struggle to reverse these spectral artifacts.

`ModularSRNet` addresses this through three design choices:
* **16 Residual-in-Residual Dense Blocks (RRDB)** (`ch=128`) for dense local feature extraction within a compact 5M-parameter budget.
* **Single-Stage Spatial Bottleneck (`downsample_steps=1`)**: Downsamples $256\times256$ inputs to $128\times128$ before decoding, expanding the effective receptive field to smooth broad PCA banding while filtering out high-frequency compression noise.
* **Composite Spatial + Frequency Loss**: Combines pixel-wise $\mathcal{L}_1$ loss ($2.0\times$), VGG perceptual feature loss ($0.3\times$), and Fast Fourier Transform ($\mathcal{L}_{\text{FFT}}$) frequency supervision ($0.01\times$) to enforce high-frequency texture recovery.

## Benchmark Performance

Evaluated on 550 test images ($256\times256$ crops from DIV2K, Flickr2K, and LSDIR) across PCA component counts $K \in \{15, 20, 30, 40, 50\}$:

| Model Configuration | Downsample Stage | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unprocessed PCA Input | — | 25.26 dB | 0.7303 | 0.2776 | 0.2334 |
| Flat ResNet | DS 0 | 26.10 dB | 0.7803 | 0.1267 | 0.1333 |
| **Encoder-Decoder (Best)** | **DS 1** | **26.14 dB** | **0.7825** | **0.1255** | **0.1286** |
| Heavy Downsample | DS 2 | 25.93 dB | 0.7719 | 0.1334 | 0.1382 |
| Extreme Downsample | DS 3 | 25.46 dB | 0.7522 | 0.1460 | 0.1577 |

## Project Files
* `bettermodel.py` — `ModularSRNet` architecture, `PCASRDataset` data loader, and loss definitions.
* `othermetrics.py` — Full evaluation pipeline computing PSNR, SSIM, LPIPS, and DISTS across all PCA levels.
* `checkalltest.py` — Lightweight PSNR-only evaluation script.
* `encoderdecoder/model_best.pth` — Saved weights for the best-performing `DS 1` model.

## Quick Start

Install the required dependencies:
```bash
pip install torch torchvision opencv-python numpy pillow lpips DISTS-pytorch
```

Structure your dataset directory as follows:
```text
data_root/
├── PCA15/
│   ├── train/ (LR2/, HR/)
│   ├── valid/ (LR2/, HR/)
│   └── test/  (LR2/, HR/)
├── PCA20/
├── PCA30/
├── PCA40/
└── PCA50/
```

Run the full test-set evaluation:
```bash
python othermetrics.py
```

Generate sample reconstructed images:
```bash
python generate_sample_imgs.py
```
