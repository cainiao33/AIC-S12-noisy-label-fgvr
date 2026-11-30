# S12 · Xingzhihai — Fine-grained Image Recognition with Noisy Labels (based on CLIP)

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/切换语言-简体中文-red?style=for-the-badge" alt="简体中文"></a>
  <a href="README_en.md"><img src="https://img.shields.io/badge/切换语言-English-blue?style=for-the-badge" alt="English"></a>
</p>

> **Overview**: The task gives you 90,197 natural flora-and-fauna images across 500 fine-grained classes, with labels inherited from web data and therefore noisy; the 49,857-image test set is manually annotated and partly degraded by compression. We fully fine-tune the CLIP ViT-B/32 visual tower at 448px. Training runs two co-teaching networks that cross-select each other's lowest-loss 95% of samples, so mislabeled images stay out of the small-loss set; rare classes are shielded from this filter (loss = `-inf`) and oversampled under a sqrt cap; a cosine head with margin 0.2 and training-time logit adjustment (τ=1.0) handles the class prior. Inference fuses 10 views at each of two resolutions (448/544) under the same fp16 numeric path as the platform submission — fully deterministic and re-computable on CPU.
>
> **Result**: **National Finals 2nd Prize**, Algorithm Challenge Track S12, 8th Global Campus AI Algorithm Elite Competition (AIC) · semifinal platform score **77.13953114964676** (the released weights are the ones behind that submission; 49,857 rows × 500 classes).
>
> **Quick run**: after `pip install -r requirements.txt`, obtain the official train/test images through official channels (contest data is not redistributed in this repo), download the weights from [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) into `weights/`, then run `python code/predict_s12.py --test-root <test set> --output-dir outputs/predict` (works on CPU). Full commands and known pitfalls: [docs/](docs/).

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8.0-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![AIC Competition](https://img.shields.io/badge/AIC-2026-green.svg)](https://www.aicomp.cn/)

---

## 📖 Introduction

This repository is the complete open-source solution of the **AIC Global Campus AI Algorithm Elite Competition, Algorithm Challenge Track S12, National 2nd Prize**. The task:

- 500 fine-grained classes (anonymized by the organizer as IDs `0000`–`0499`), 90,197 training images whose labels come from web data and include wrong and loosely-related annotations;
- 49,857 test images, manually annotated, some degraded by compression or downscaling;
- backbone restricted to CLIP ViT-B/32, no model ensembling, metric is top-1 accuracy.

- Task page (rules, in Chinese): <https://www.aicomp.cn/tracks/tracks-1/3714.html> · Bylaws: <https://www.aicomp.cn/bylaws>
- Official document archive (organizer copyright, kept for reproduction reference): [docs/official/](docs/official/)

### Key designs

- **🎯 Co-teaching dual networks (noisy-label core)**: networks A and B start from the same init with B's head perturbed by 2%; at every step each network trains on the peer's lowest-loss 95% of samples — mislabeled images score high losses under both networks and get dropped persistently. The forget ratio (0.05) ramps linearly from 0 within the first epoch to avoid dropping good samples early on
- **🛡️ Small-class protection (long-tail core)**: samples of classes with fewer than 0.5× the median count get loss `-inf` — they never enter the dropped 5% — plus oversampling by a factor of `min(4, √(median/count))`
- **⚙️ Cosine head + prior alignment**: features and weights are L2-normalized before the dot product; learnable scale converges from 50.70 to 17.58; target-class margin 0.2; training-time logit adjustment (τ=1.0) reweights head classes by the post-oversampling class frequencies; label smoothing 0.1
- **📦 Dual-resolution multi-view fusion**: 10 views per image at each of 448/544 (center crops weighted ×3), features quantized to float16 before weighted fusion — the numeric path is bit-identical to the platform submission; per-image seeding makes results independent of batch size and worker count
- **🔍 CPU re-computation channel**: `verify_saved_pools` recomputes the fused logits in pure math on CPU and checks them batch-by-batch against references (rtol 1e-5 + argmax consistency)

> Note: co-teaching, logit adjustment and test-time multi-view augmentation are established techniques; the work here is adapting and tuning the combination for this task's three data characteristics (noisy labels, long-tailed classes, compressed test images) and making the whole pipeline re-computable. `code/` is **byte-identical** to the competition submission package (hash table in [docs/repro-notes.md](docs/repro-notes.md)).

---

## 🏆 Results

| Metric | Value |
|------|------|
| **Award** | 8th Global Campus AI Algorithm Elite Competition, Track S12 — **National Finals 2nd Prize** |
| **Semifinal score** | **77.13953114964676** (status DONE; re-computable with the released weights) |
| **Test scale** | 49,857 images × 500 classes, top-1 accuracy |
| **Backbone** | CLIP ViT-B/32 (visual tower fully fine-tuned at 448px, 30 epochs) |
| **Inference** | runs on CPU; fully deterministic (per-image seeding, independent of batch/workers) |
| **Released weights** | `s12_final.pt`, 337MB (epoch 30 / `used_ema=false` / scale≈17.5831), [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) |

---

## 🧠 Method

```
Training: augmentation → CLIP visual tower (448px, bicubic pos-embed interpolation) → cosine head (margin + logit adjustment)
          └─ co-teaching: A/B networks each train on the peer's lowest-loss 95% of samples
          └─ small classes: loss=-inf never dropped + sqrt-capped oversampling
          └─ LLRD 0.7 / EMA 0.9998 / JPEG-degradation augmentation / fp16 AMP

Inference: 448/544 × {orig, 5×mild random crops, 4×center crops (weight ×3)}
           → fp16 feature quantization → within-resolution weighted fusion → 50/50 cross-resolution fusion → argmax
```

The training recipe is fixed in `S12_RECIPE` (448px / 30 epochs / batch 32 / seed 0). Full details (all hyperparameters, the numeric protocol, determinism design): **[docs/method.md](docs/method.md)** (Chinese).

---

## 📂 Repository Layout

```
├── README.md / README_en.md
├── LICENSE / NOTICE            # MIT; CLIP attribution & data statements
├── requirements.txt
├── code/
│   ├── train_s12.py            # training entry
│   ├── predict_s12.py          # inference & submission packing entry
│   ├── s12_training.py         # recipe & main loop (co-teaching etc.)
│   ├── s12_training_ops.py     # training ops (LLRD/DropPath/JPEG degradation etc.)
│   ├── s12_inference.py        # multi-view fusion & submission numeric protocol
│   └── third_party/CLIP/       # unmodified OpenAI CLIP copy (MIT, kept in place)
├── data/                       # user-provided competition data (see data/README.md)
├── docs/
│   ├── method.md               # full method write-up (Chinese)
│   ├── repro-notes.md          # repro notes & known issues (Chinese)
│   └── official/               # official organizer documents (organizer copyright)
├── scripts/
│   ├── make_class_names.py     # regenerates the class-id table (byte-identical)
│   └── make_head_init.py       # rebuilds the head init (with distribution-fingerprint self-checks)
└── weights/README.md           # weight download & verification (not in git; via Release)
```

---

## 🚀 Quick Start

**Environment** (Python 3.11/3.12): install a CUDA-matched PyTorch 2.8.0 + torchvision 0.23.0 from [pytorch.org](https://pytorch.org) first, then:

```bash
python -m pip install -r requirements.txt
```

**Data preparation** (per contest rules the competition data is NOT redistributed here):

1. **Training images**: organized as `0000/`, `0001/` … class subdirectories (obtain via official channels)
2. **`data/train_paths.txt` + `data/train_labels.npy`**: official release format (90,197-line path list + aligned labels)
3. **`data/head_init.npz`**: classifier-head init, rebuilt via `scripts/make_head_init.py` (provenance forensics & usage in [data/README.md](data/README.md), Chinese)
4. `data/class_names.json` ships with the repo (class-id table, byte-identically regenerable)

**Training** (self-checks: `--check-deps` / `--check-data` / `--show-config`; each epoch saves a ~353MB checkpoint, 30 epochs ≈ 10.6GB):

```bash
python code/train_s12.py --train-root /path/to/train --output-dir outputs/train
```

**Inference & submission packing** (loads `weights/s12_final.pt` by default; CPU works, `--device cuda` to accelerate):

```bash
# with released weights
python code/predict_s12.py --test-root /path/to/test --output-dir outputs/predict

# with your own retrained weights (pass --checkpoint explicitly — see known issues)
python code/predict_s12.py --test-root /path/to/test \
    --checkpoint outputs/train/s12_final.pt --output-dir outputs/predict
```

---

## 📊 Data & Weights

| File | Source | sha256 |
|---|---|---|
| `clip_pretrained.pt` | [OpenAI official ViT-B-32.pt](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) (byte-identical to what we used; not redistributed) | `40d36571…` |
| `s12_final.pt` | [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) (fine-tuned by our team on the official training set for 30 epochs) | `2d75f27c…` |
| Competition data files | official channels + `scripts/` rebuild ([data/README.md](data/README.md)) | —— |

`s12_final.pt` lineage: OpenAI CLIP ViT-B/32 visual tower fine-tuned for 30 epochs on the official training set (the data itself is not redistributed); verification flow and checkpoint metadata in [docs/repro-notes.md](docs/repro-notes.md).

---

## ⚠️ Known Issues (read before reproducing)

1. **EMA guard**: the inference loader rejects checkpoints with `used_ema=true`; if your own retraining picks EMA in the final epoch, use that epoch's raw weights or relax the guard yourself
2. **Command linkage**: without `--checkpoint` the released weights are loaded — pass it explicitly when reproducing from your own training
3. **head_init provenance**: the original generation script is lost; `make_head_init.py` is a functionally-equivalent rebuild validated by distribution fingerprints (forensics summary in [data/README.md](data/README.md)); a rebuilt W differs numerically and changes the training trajectory — use the released weights to reproduce the platform score
4. **The 20% model-selection subset is in-sample** (inside the training set): it only decides which checkpoint gets saved, not the gradients; score credibility rests on the platform submission

Full list in [docs/repro-notes.md](docs/repro-notes.md).

---

## 📚 Documentation

| Doc | Content |
|---|---|
| [docs/method.md](docs/method.md) | Full method (all training hyperparameters, inference numeric protocol, determinism, limitations) — Chinese |
| [docs/repro-notes.md](docs/repro-notes.md) | Repro notes, diffs vs competition package, hash table, head_init forensics, score verification — Chinese |
| [data/README.md](data/README.md) | Data schema, head_init provenance & rebuild — Chinese |
| [docs/official/](docs/official/) | Official organizer document archive |

---

## 📄 License

- Original code & docs by our team: [MIT License](LICENSE)
- `code/third_party/CLIP/`: unmodified OpenAI CLIP copy under its original MIT license (Copyright © 2021 OpenAI)
- Competition data, derivatives, and official documents: copyright & distribution boundaries in [NOTICE](NOTICE)

---

## 🙏 Acknowledgements

- [OpenAI CLIP](https://github.com/openai/CLIP) — pretrained weights and implementation
- The organizers of the 8th Global Campus AI Algorithm Elite Competition and the S12 problem team
