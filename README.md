# Edge-Optimized Super-Resolution via Structural Re-parameterization and Distillation Overdrive

Lightweight AI-based Image Super-Resolution system optimized for edge deployment under strict parameter constraints.

Built as part of the Multimedia Processing and Analysis course project at IIITDM Kancheepuram.

---

## Overview

This project focuses on designing an efficient Single Image Super-Resolution (SISR) architecture capable of delivering high-quality ×4 image upscaling while remaining deployable on resource-constrained hardware.

The model is inspired by the SPAN (Swift Parameter-free Attention Network) architecture and introduces several optimization strategies:

- Structural Re-parameterization
- Parameter-free Attention
- ICNR-based artifact suppression
- Two-phase perceptual distillation training
- Lightweight deployment-oriented architecture design

The system was developed under the NTIRE 2024 Tiny Track constraint of:

- Less than 155K parameters
- Real-time inference capability
- Competitive PSNR and SSIM

Final deployed model metrics:

| Metric | Result |
|---|---|
| Parameters | 144,270 |
| Inference Latency | 13.77 ms |
| PSNR | 27.10 dB |
| SSIM | 0.8223 |
| Hardware | Tesla T4 |

---

# Key Features

- Lightweight edge-deployable SR architecture
- Structural re-parameterization for efficient inference
- VGG19-based perceptual distillation
- ICNR initialization to reduce checkerboard artifacts
- Real-time web inference application
- FLOPs, runtime, and parameter benchmarking utilities
- Deployment-focused architecture design

---

# Architecture Overview

The architecture follows the SPAN-Mobile+ pipeline:

1. Initial Feature Extraction
2. Sequential SPAB Blocks
3. Multi-level Feature Aggregation
4. PixelShuffle Reconstruction

The model uses custom SPAB (Swift Parameter-free Attention Blocks) combined with Conv3XC structural re-parameterization.

---

# Structural Re-parameterization

During training:

- Multi-branch convolution paths are used:
  - 1×1 → 3×3 → 1×1
  - Skip branch

During inference:

- All branches are algebraically fused into a single 3×3 convolution kernel.

Benefits:
- Higher representational power during training
- Faster inference during deployment
- Reduced runtime overhead

---

# Distillation Overdrive

Training was divided into two phases.

## Phase 1
- Charbonnier Loss
- Pixel-level structural learning

## Phase 2
- VGG19 perceptual distillation
- λ = 0.5 aggressive perceptual weighting
- Texture-focused refinement

This enabled the lightweight model to preserve high-frequency textures despite extreme parameter constraints.

---

# ICNR Initialization

The PixelShuffle upsampling layer uses ICNR initialization to reduce checkerboard artifacts commonly observed in sub-pixel convolution-based super-resolution systems.

---

# Repository Structure

```bash
.
├── Benchmarks
│   ├── 1_runtime.png
│   ├── 1_runtime.py
│   ├── 2_params.py
│   ├── 3_flops.py
│   ├── 4_test_psnr.py
│   ├── model_report.txt
│   └── paper_benchmark.csv
│
├── notebooks
│   ├── v9.ipynb
│   └── visualisations.ipynb
│
├── Report
│   ├── titans_demo.mp4
│   ├── Titans_ppt.pptx
│   └── Titans_report.pdf
│
├── trained_models
│   └── checkpoints_v9
│       ├── best.pth
│       ├── final.pth
│       └── latest.pth
│
├── web_app
│   ├── app.py
│   ├── static
│   │   ├── script.js
│   │   └── style.css
│   └── templates
│       └── index.html
│
├── requirements.txt
└── v9.py
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/edge-optimized-super-resolution.git
cd edge-optimized-super-resolution
```

## Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running Inference

## Using Python

```bash
python v9.py
```

---

# Running the Web Application

```bash
cd web_app
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

---

# Benchmark Utilities

Inside `Benchmarks/`

| Script | Purpose |
|---|---|
| `1_runtime.py` | Runtime benchmarking |
| `2_params.py` | Parameter counting |
| `3_flops.py` | FLOPs calculation |
| `4_test_psnr.py` | PSNR evaluation |

---

# Training Strategy

## Dataset
- DIV2K

## Evaluation Datasets
- Set5
- Set14
- BSD100

## Training Pipeline

### Phase 1
- Charbonnier Loss
- Structural learning

### Phase 2
- VGG19 Distillation
- Texture refinement

---

# Web Application

The repository includes a lightweight browser-based inference interface for testing low-resolution to high-resolution image reconstruction.

Features:
- Image upload
- Real-time SR inference
- Before/After comparison

---

# Team Members

## Prasanna Kumar M (CS23B1011)
- Structural re-parameterization
- SPAB block design
- Architecture search
- Feature aggregation

## Adhishwar G (CS23B1013)
- Distillation pipeline
- ICNR initialization
- Two-phase training strategy
- Loss engineering

## Jagadeesh K K (CS23B1084)
- Benchmark evaluation
- Parameter auditing
- Comparative analysis
- Web deployment

---

# Future Work

- Quantization-aware training
- ONNX/TensorRT deployment
- Mobile inference optimization
- INT8 deployment
- Real-time video super-resolution

---

# References

- SPAN: Swift Parameter-free Attention Network
- NTIRE 2024 Efficient Super-Resolution Challenge
- ESRGAN
- VGG19 Perceptual Loss
- ICNR Initialization

---

# Acknowledgements

Professor:  
Dr. Mukku Nisanth Kartheek

Course:  
Multimedia Processing and Analysis

Institution:  
IIITDM Kancheepuram
