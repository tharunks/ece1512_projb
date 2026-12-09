# ECE1512 Project B: JPEG Restoration and RDVQ-Inspired Learned Compression

Code, trained checkpoints and results for ECE1512 Project B. The repository has two parts:

1. **JPEG artifact restoration.** A residual CNN post-processes decoded JPEG images. The JPEG bitstream and bitrate are unchanged.
2. **Learned compression.** A vector-quantized codec. It codes hard integer indices and trains its rate term through a temperature-controlled soft assignment, in the spirit of RDVQ. It is compared against JPEG and ablated over the rate weight λ and the codebook size K.

## Repository layout

| Path | Contents |
|---|---|
| `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` | Part 1 notebook (executed, with outputs) |
| `jpeg_restoration_notebook/runs/spatial_only/` | Restoration checkpoint (`best.pt`, `last.pt`), `config.json`, `history.json` |
| `jpeg_restoration_notebook/runs/results/` | Restoration test metrics (`metrics_table.csv`, `gains_over_jpeg.csv`, `metrics_long.csv`) and figures |
| `dnn_compression_notebook/DNN_Compression_Student.ipynb` | Part 2 notebook (soft-quantization TODOs completed, executed) |
| `dnn_compression_notebook/runs/solution_larger_*/` | Main codec run (K = 256, λ = 1e-4): checkpoints, history, test metrics, sweep summaries, `jpeg_comparison/` |
| `dnn_compression_notebook/runs/sweep_*`, `codebook_*` | Ablation runs (λ ∈ {0, 1e-3, 1e-2}; K ∈ {32, 64, 128}) |
| `dnn_compression_notebook/runs/shared_data_splits.json` | Exact file lists used by every codec run |
| `requirements.txt` | Dependencies for both notebooks |

The dataset is not committed (see step 2).

## 1. Environment

Tested on macOS, Apple M5 Pro (24 GB), PyTorch MPS backend, fp32. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt ipykernel
```

| Package | Version used |
|---|---|
| Python | 3.14.10 |
| PyTorch | 2.15.0 |
| torchmetrics | 1.9.0 |
| Pillow | 13.0.0 |

Both notebooks pick CUDA, then MPS, then CPU automatically. The training times below are for MPS.

## 2. Data

Dataset: ADP histopathology patches, 1 µm/pixel, bicubic, from the Hugging Face dataset [`LeonYe/ADPPatches`](https://huggingface.co/datasets/LeonYe/ADPPatches) (also provided by the course as `data_1um_bicubic.zip`). Place it so that this layout exists:

```
data_1um_bicubic/
    train/   12,616 PNG images, 272×272 RGB
    val/      1,576 PNG images
    test/     1,576 PNG images
```

Check the counts:

```bash
for s in train val test; do ls data_1um_bicubic/$s | wc -l; done
```

## 3. Reproduce Part 1: JPEG restoration

1. Open `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` **from its own folder**, because its relative paths depend on that. Select the `.venv` kernel.
2. Keep the configuration cell as committed: `MODE = "full"`, `TRAIN_MODELS = True`, `TRAIN_QUALITIES = [10, 30, 50]`. The test qualities are {10, 20, 30, 40, 50}.
3. Run All. Training takes about 86 s per epoch for 3 epochs, and the test evaluation about 2 min.

Outputs:
- `runs/spatial_only/best.pt` is the checkpoint with the best validation PSNR.
- `runs/results/` holds the per-quality test metrics, `training_curves.png`, `quality_curves.png` and `comparison_*_q*.png`.

To evaluate the committed checkpoint without retraining, set `TRAIN_MODELS = False`.

## 4. Reproduce Part 2: learned codec

1. Open `dnn_compression_notebook/DNN_Compression_Student.ipynb` from its own folder.
2. Keep the committed settings:
   - `MODE = 'larger'`;
   - `TRAIN_CONFIG = dict(epochs=40, lr=2e-4, rate_weight=1e-4, ...)`;
   - `RUN_SWEEP = True`, `RUN_CODEBOOK_SWEEP = True`, `RUN_DENSE_JPEG = False`.
3. Run All. In order, the notebook:
   - runs the correctness checks for the soft-quantization TODOs;
   - runs the warm start: 8 epochs of continuous autoencoder training, then a k-means codebook initialization (about 17 s);
   - trains the main model (40 epochs, about 94 s);
   - trains the λ sweep {0, 1e-3, 1e-2} and the K sweep {32, 64, 128}, all with the same splits and seed;
   - evaluates the test set, writes and decodes a bitstream for every test image, and compares against JPEG.

Each run writes a new timestamped folder under `runs/`. The main run folder contains:
- `config.json`, `history.csv`, `warmup.json`, `data_protocol.json`;
- `test_metrics.json`, `validation_sweep.json`, `validation_codebook_sweep.json`, `ablation_summary.json`;
- `best.pt`, `last.pt`;
- figures (`learning_curves.png`, `reconstructions.png`, `ablation_rd.png`);
- `jpeg_comparison/`, which holds `per_image.csv`, `summary.json`, the RD plots, and example bitstreams (`.ecvq`) with their decoded images and JPEG files.

## 5. Expected results

Small differences in the last digit are expected, because MPS is not bit-deterministic.

**JPEG restoration**, 1,576 test images, 256×256 centre crops:

| Q | bpp | JPEG PSNR / SSIM | Restored PSNR / SSIM |
|---|---|---|---|
| 10 | 0.600 | 26.37 / 0.7708 | 28.27 / 0.8304 |
| 20 (unseen) | 0.879 | 28.87 / 0.8378 | 30.85 / 0.8867 |
| 30 | 1.119 | 30.24 / 0.8681 | 32.06 / 0.9077 |
| 40 (unseen) | 1.319 | 31.13 / 0.8858 | 32.78 / 0.9182 |
| 50 | 1.507 | 31.84 / 0.8985 | 33.28 / 0.9251 |

**Learned codec**, 256 test images, 64×64 centre crops:
- PSNR 31.64 dB, SSIM 0.901.
- 1.30 bpp of zlib index payload; the estimated rate under the learned prior is 1.95 bpp.
- The index-decoding check passes for all 256 images.

**JPEG comparison** (full JPEG files, headers included):

| Quality | bpp | PSNR | SSIM |
|---|---|---|---|
| Q20 | 2.04 | 29.48 | 0.834 |
| Q30 | 2.28 | 30.86 | 0.864 |
| Q50 | 2.68 | 32.46 | 0.895 |

## 6. ML reproducibility checklist

| Item | Setting |
|---|---|
| **Dataset splits** | Official folders: train 12,616 / val 1,576 / test 1,576. Codec runs use 1,024 train / 128 val / 256 test images, chosen by a seeded shuffle (seed 1512 + split offset). Test = positions 128–383 of the shuffled test list. Exact lists: `runs/shared_data_splits.json` and each run's `data_protocol.json`. |
| **Image sizes** | Source images 272×272 RGB. Restoration: 256×256 crops (random crop + horizontal flip in training, centre crop for val/test). Codec: 64×64 crops (random crop + flip in training, centre crop for val/test); latent 16×32×32 per crop. |
| **JPEG settings** | Pillow 13.0.0, `subsampling=0` (4:4:4), `optimize=False`, standard tables. Restoration: train Q ∈ {10, 30, 50}, test Q ∈ {10, 20, 30, 40, 50} (20 and 40 unseen). Codec comparison: Q ∈ {1, 10, 20, 30, 50, 70, 90}. |
| **Seeds** | Restoration 42. Codec 1512 for model init, data shuffles and loaders; the same value is used for every ablation run. |
| **Restoration model / training** | 5 conv 3×3, 32 channels, ReLU, global residual, output clamped to [0, 1], 29,507 params. L1 loss. AdamW lr 2e-4, weight decay 1e-4, cosine schedule, batch 16, 3 epochs. |
| **Codec model / training** | Encoder: conv 4×4 stride 2 → residual block → 1×1 to D = 16. Mirrored decoder with sigmoid output. 195,987 params. Loss MSE + λ·R_soft with λ = 1e-4. Adam lr 2e-4, batch 32, 40 epochs, gradient clipping at 1.0. |
| **Codebook settings** | K = 256, D = 16, trained jointly. Warm start: 8 epochs of continuous AE training (Adam lr 1e-3), then k-means (20 iterations on 32,768 latents). Temperature τ₀ = median nearest-codeword squared distance (0.0301), τ₁ = 0.2·τ₀, geometric decay. Straight-through estimator; no commitment loss. Prior logits start at zero (uniform). |
| **Rate-accounting rules** | bpp = 8 · bytes / (H · W) of the original image. JPEG: full file including all headers (625 bytes of header per file at these settings). Codec: index payload bytes only (zlib, ECV1 format), as the notebook specifies; the 135-byte header and the 790,617-byte model file are excluded. The context arithmetic coder (ECV2) was not used, because no context tables were fitted. |
| **Index-decoding check** | For each of the 256 test images: encode → write bitstream → read → decode indices → decoder. The result is checked against the encoder-side reconstruction with `torch.testing.assert_close`. 256/256 pass, and an odd-size round trip also passes. |
| **Model selection** | Restoration: best validation PSNR. Codec: lowest hard validation MSE + λ·R_hard. The λ and K ablations are compared on validation only. The test set is never used for selection. |
| **Ablations** | λ ∈ {0, 1e-4, 1e-3, 1e-2} at K = 256; K ∈ {32, 64, 128, 256} at λ = 1e-4. All other settings fixed. |
| **Metrics** | PSNR on [0, 1] RGB (MSE floor 1e-10). Restoration SSIM: own implementation, 11×11 Gaussian window, σ = 1.5, valid windows only. Codec SSIM: torchmetrics (reflect padding). The two conventions differ by about 1e-4. |
| **Hardware / time** | Apple M5 Pro, 24 GB, MPS fp32. Restoration: about 4.5 min training + 2 min test. Codec: about 2 min per run, including each ablation run. |
| **Non-determinism** | MPS kernels are not bit-deterministic. Reruns with the same seed can differ slightly in the last reported digit. |

## 7. Known limitations

- Both networks were still improving when training stopped (3 and 40 epochs), so the reported numbers are lower bounds.
- The learned unigram prior stays close to uniform within 1,280 steps, so λ is a weak rate control and K is the effective one.
- At 64×64, JPEG's 625-byte header adds about 1.22 bpp, which favours the codec under the default rate rule.
- JPEG Q = 15 and 25 were not evaluated for restoration.
