# S12 · 星之海 — 噪声标签下的细粒度图像识别（基于 CLIP）

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/切换语言-简体中文-red?style=for-the-badge" alt="简体中文"></a>
  <a href="README_en.md"><img src="https://img.shields.io/badge/切换语言-English-blue?style=for-the-badge" alt="English"></a>
</p>

> **概述**：赛题数据为 90,197 张带噪标签的自然动植物细粒度图像（500 类），测试集 49,857 张、部分存在压缩退化。方案在 CLIP ViT-B/32 视觉塔上做 448px 全量微调：co-teaching 双网互取对方损失最小的前 95% 样本交叉训练，噪声标签被持续过滤在小损失集之外；小类样本 loss 置 `-inf` 永不过滤，配合 sqrt 封顶过采样应对长尾；余弦分类头加 margin 0.2 与训练期 logit adjustment（τ=1.0）。推理在 448/544 双分辨率下各取 10 视角做特征加权融合，fp16 数值路径与平台提交一致，CPU 即可复算平台分。
>
> **成绩**：第八届全球校园人工智能算法精英大赛（AIC）算法挑战赛道 S12 **全国总决赛二等奖** · 半决赛平台分 **77.13953114964676**（仓库发布权重即平台提交所用，可复算；49,857 行 × 500 类）。
>
> **怎么跑**：`pip install -r requirements.txt` 后，训练/测试图像经官方渠道自备（赛事数据依规则不随仓库分发），从 [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) 下载权重放入 `weights/`，执行 `python code/predict_s12.py --test-root <测试集目录> --output-dir outputs/predict`（CPU 可跑）。完整命令与已知问题见 [docs/](docs/)。

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8.0-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![AIC Competition](https://img.shields.io/badge/AIC-2026-green.svg)](https://www.aicomp.cn/)

---

## 📖 项目简介

本仓库是 **AIC 全球校园人工智能算法精英大赛 · 算法挑战赛道 S12 全国二等奖** 的完整开源方案。赛题设定：

- 500 个细粒度类别（官方匿名化为编号 `0000`–`0499`），训练图像 90,197 张，标签来自网络数据，含错误标注与弱相关标注；
- 测试图像 49,857 张，人工精标，其中部分被压缩或降分辨率；
- 骨干限定 CLIP ViT-B/32，禁止模型集成，评测指标 top-1 accuracy。

- 赛题页（规则原文）：<https://www.aicomp.cn/tracks/tracks-1/3714.html> · 大赛章程：<https://www.aicomp.cn/bylaws>
- 官方文件存档（版权归主办方，仅作复现参考）：[docs/official/](docs/official/)

### 核心设计

- **🎯 co-teaching 双网（噪声标签核心）**：A/B 两网同源初始化，B 的分类头加 2% 扰动；每个 step 互取对方损失最小的前 95% 样本交叉训练——错标样本在双网下损失均偏高，会被持续丢弃。遗忘率 0.05 在第 1 个 epoch 内从 0 线性爬升，避免训练初期误丢
- **🛡️ 小类保护（长尾核心）**：样本数 < 0.5×中位数的类别，其样本 loss 置 `-inf`，永不进入被丢弃的 5%；同时按 `min(4, √(中位数/类样本数))` 倍过采样
- **⚙️ 余弦头 + 类先验对齐**：特征与权重 L2 归一化后取内积，可学习 scale 由 50.70 收敛至 17.58；目标类 margin 0.2，训练期 logit adjustment 按过采样后类频压制头部类（τ=1.0），label smoothing 0.1
- **📦 双分辨率多视角融合推理**：448/544 各 10 视角（中心裁剪权重 ×3），特征经 float16 量化后加权融合——数值路径与平台提交逐位一致；逐图播种，结果与 batch/worker 数无关
- **🔍 CPU 复算自证**：`verify_saved_pools` 在 CPU 上以纯数学重算融合 logits，与参考逐批比对（rtol 1e-5 + argmax 一致性）

> 说明：co-teaching、logit adjustment、测试时多视角增强均为公开方法，本项目的工作是针对本题三个数据特性（标签含噪、类别长尾、测试图压缩退化）完成组合适配与调参，并做到全流程可复算。`code/` 与参赛提交包**逐字节一致**（哈希表见 [docs/repro-notes.md](docs/repro-notes.md)）。

---

## 🏆 竞赛成果

| 指标 | 成绩 |
|------|------|
| **竞赛奖项** | 第八届全球校园人工智能算法精英大赛 · 算法挑战赛道 S12 **全国总决赛二等奖** |
| **半决赛平台分** | **77.13953114964676**（状态 DONE；仓库发布权重可复算） |
| **测试规模** | 49,857 张 × 500 类，top-1 accuracy |
| **骨干** | CLIP ViT-B/32（视觉塔 448px 全量微调，30 epoch） |
| **推理特性** | CPU 可跑；数值完全确定（逐图播种，与 batch/worker 无关） |
| **发布权重** | `s12_final.pt`，337MB（epoch 30 / `used_ema=false` / scale≈17.5831），见 [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) |

---

## 🧠 方法

```
训练：数据增强 → CLIP 视觉塔（448px，位置嵌入 bicubic 插值）→ 余弦头（margin + logit adjustment）
      └─ co-teaching：A/B 双网各用"对方损失最小"的前 95% 样本交叉训练
      └─ 小类 loss=-inf 永不过滤 + sqrt 封顶过采样
      └─ 分层学习率 LLRD 0.7 / EMA 0.9998 / JPEG 退化增强 / fp16 AMP

推理：448/544 × {原图, 5×轻度随机裁剪, 4×中心裁剪(权重×3)}
      → 特征 fp16 量化 → 分辨率内加权融合 → 双分辨率 50/50 融合 → argmax
```

训练配方固定于 `S12_RECIPE`（448px / 30 epoch / batch 32 / seed 0）。全部超参数、数值协议与确定性设计见 **[docs/method.md](docs/method.md)**。

---

## 📂 项目结构

```
├── README.md / README_en.md
├── LICENSE / NOTICE            # MIT；CLIP 归属与数据声明
├── requirements.txt
├── code/
│   ├── train_s12.py            # 训练入口
│   ├── predict_s12.py          # 推理与提交打包入口
│   ├── s12_training.py         # 训练配方与主循环（co-teaching 等）
│   ├── s12_training_ops.py     # 训练算子（LLRD/DropPath/JPEG 退化等）
│   ├── s12_inference.py        # 多视角融合与提交数值协议
│   └── third_party/CLIP/       # OpenAI CLIP 未修改副本（MIT，原位保留）
├── data/                       # 使用者自备赛事数据（见 data/README.md）
├── docs/
│   ├── method.md               # 完整技术方法
│   ├── repro-notes.md          # 复现说明与已知问题
│   └── official/               # 主办方官方文件存档（版权归主办方）
├── scripts/
│   ├── make_class_names.py     # 重新生成类别编号表（逐字节再生）
│   └── make_head_init.py       # 重建分类头初始化（带分布指纹自校验）
└── weights/README.md           # 权重下载与校验（不入 git，Release 分发）
```

---

## 🚀 快速开始

**环境**（Python 3.11/3.12）：先按显卡从 [pytorch.org](https://pytorch.org) 安装 CUDA 版 PyTorch 2.8.0 + torchvision 0.23.0，再装其余依赖：

```bash
python -m pip install -r requirements.txt
```

**数据准备**（依赛事规则「赛事数据仅限用于本次比赛」，本仓库不分发任何赛事数据）：

1. **训练图像**：根目录下按 `0000/`、`0001/` … 类别子目录组织（官方渠道自备）；
2. **`data/train_paths.txt` + `data/train_labels.npy`**：官方发布格式（90,197 行路径清单 + 同序标签）；
3. **`data/head_init.npz`**：分类头初始化，由 `scripts/make_head_init.py` 重建（来历考证见 [data/README.md](data/README.md)）；
4. `data/class_names.json` 随仓库提供（类别编号表，脚本可逐字节再生）。

**训练**（自检入口 `--check-deps` / `--check-data` / `--show-config`；每 epoch 存约 353MB checkpoint × 30 epoch ≈ 10.6GB）：

```bash
python code/train_s12.py --train-root /path/to/train --output-dir outputs/train
```

**推理与提交打包**（默认加载 `weights/s12_final.pt`；CPU 可跑，`--device cuda` 加速）：

```bash
# 使用发布权重
python code/predict_s12.py --test-root /path/to/test --output-dir outputs/predict

# 使用自训权重（务必显式传 --checkpoint，见已知问题）
python code/predict_s12.py --test-root /path/to/test \
    --checkpoint outputs/train/s12_final.pt --output-dir outputs/predict
```

---

## 📊 数据与权重

| 文件 | 获取方式 | sha256 |
|---|---|---|
| `clip_pretrained.pt` | [OpenAI 官方 ViT-B-32.pt](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt)（与本仓所用逐字节一致，不随仓库分发） | `40d36571…` |
| `s12_final.pt` | [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0)（本团队在官方训练集上微调 30 epoch 所得） | `2d75f27c…` |
| 赛事数据四件套 | 官方渠道自备 + `scripts/` 重建（[data/README.md](data/README.md)） | —— |

`s12_final.pt` 血统：OpenAI CLIP ViT-B/32 视觉塔在赛题官方训练集上微调 30 epoch（训练数据本身不分发）；校验流程与 checkpoint 元数据见 [docs/repro-notes.md](docs/repro-notes.md)。

---

## ⚠️ 已知问题（复现前必读）

1. **EMA 权重守卫**：推理入口拒载 `used_ema=true` 的 checkpoint；自训若终轮选中 EMA，改用当轮 raw 权重或自行放宽守卫
2. **命令衔接**：不传 `--checkpoint` 时默认加载发布权重；重训复现务必显式传参
3. **head_init 来历**：原始生成脚本已失传，`make_head_init.py` 为经分布指纹验证的功能等价重建（取证结论见 [data/README.md](data/README.md)）；重建 W 与原件数值不同，训练轨迹随之改变——复现平台分请直接使用发布权重
4. **择优子集 in-sample**：用于逐轮择优的 20% 分层子集（`random_state=42`）包含于训练集内，只影响保存哪轮 checkpoint，不影响梯度；成绩可信度以平台提交为准

完整清单见 [docs/repro-notes.md](docs/repro-notes.md)。

---

## 📚 技术文档

| 文档 | 内容 |
|------|------|
| [docs/method.md](docs/method.md) | 完整技术方法（训练全部超参、推理数值协议、确定性设计、已知局限） |
| [docs/repro-notes.md](docs/repro-notes.md) | 复现说明、与参赛包的差异清单、哈希表、head_init 取证、成绩校验流程 |
| [data/README.md](data/README.md) | 数据 schema、head_init 来历与重建 |
| [docs/official/](docs/official/) | 主办方官方文件存档 |

---

## 📄 开源协议

- 本团队原创代码与文档：[MIT License](LICENSE)
- `code/third_party/CLIP/`：OpenAI CLIP 未修改副本，保留原 MIT 许可（Copyright © 2021 OpenAI）
- 赛事数据及其派生文件、官方文件的版权归属与分发边界：见 [NOTICE](NOTICE)

---

## 🙏 致谢

- [OpenAI CLIP](https://github.com/openai/CLIP) —— 预训练权重与网络实现
- 第八届全球校园人工智能算法精英大赛主办方与 S12 赛题组
