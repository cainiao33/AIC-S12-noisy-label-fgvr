# S12:噪声标签下的细粒度图像识别鲁棒微调(Co-Teaching on CLIP)

**Robust Fine-tuning of CLIP for Fine-grained Recognition with Noisy Labels**

> 第八届全球校园人工智能算法精英大赛 · 算法挑战赛道 S12 · **全国总决赛二等奖**
> 半决赛平台报告分 **77.13953114964676**(本仓库权重可复算)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-orange) ![License](https://img.shields.io/badge/License-MIT-green)

CLIP ViT-B/32 视觉塔 448px 全量微调,以 **co-teaching 双网互选样本**过滤噪声标签,以**小类保护 + sqrt 封顶过采样**平衡长尾,以**余弦头(margin 0.2)+ 训练期 logit adjustment** 对齐类先验;推理端用 **448/544 双分辨率 × 10 视角加权特征融合**吸收测试图像的压缩退化,全程数值确定、CPU 可复算。

本仓库不含赛事数据(规则禁止再分发);代码与参赛提交包逐字节一致(哈希见 [docs/repro-notes.md](docs/repro-notes.md))。

## 赛题

500 类细粒度图像分类,训练 90,197 张(**标签含噪声**),测试 49,857 张(部分存在压缩/分辨率退化),骨干限定 CLIP ViT-B/32,评测 top-1 accuracy。

- **赛题页(规则原文)**:<https://www.aicomp.cn/tracks/tracks-1/3714.html>
- **大赛章程**:<https://www.aicomp.cn/bylaws>
- **官方文件存档**(版权归主办方,非商业复现参考):[docs/official/](docs/official/) —— 赛题说明《面向噪声标签数据的细粒度图像识别鲁棒微调》与《附件2:AIC算法挑战赛道半决赛作品提交要求》

## 方法一览

```
训练:增强 → CLIP 视觉塔(448px)→ 余弦头(margin+logit adjustment)
      └─ co-teaching:A/B 双网互取对方损失最小的前 95% 样本交叉训练
      └─ 小类 loss=-inf 永不丢弃 + min(4, sqrt(median/count)) 过采样
      └─ LLRD 0.7 / EMA / JPEG 退化增强 / fp16 AMP

推理:448/544 × {orig, 5×mild RRC, 4×中心裁剪(权重×3)}
      → fp16 数值协议 → 分辨率内加权融合 → 50/50 跨分辨率融合 → argmax
```

- 训练配方:`448px / 30 epoch / bs 32 / seed 0`,固定于 `S12_RECIPE`
- 确定性:逐图播种(`seed·1000003 + index`),视角结果与 batch/worker 无关
- 自证通道:`verify_saved_pools` 在 CPU 上复算融合 logits 并与参考逐批比对

完整技术细节(含全部超参数)见 [docs/method.md](docs/method.md)。

## 仓库结构

```
├── README.md
├── LICENSE / NOTICE            # MIT;CLIP 归属与数据声明
├── requirements.txt
├── code/
│   ├── train_s12.py            # 训练入口
│   ├── predict_s12.py          # 推理与提交打包入口
│   ├── s12_training.py         # 训练配方与主循环(co-teaching 等)
│   ├── s12_training_ops.py     # 训练算子(LLRD/DropPath/JPEG 退化等)
│   ├── s12_inference.py        # 多视角融合与提交数值协议
│   └── third_party/CLIP/       # OpenAI CLIP 未修改副本(MIT,原位保留)
├── data/                       # 使用者自备赛事数据(见 data/README.md)
├── docs/
│   ├── method.md               # 完整技术方法
│   ├── repro-notes.md          # 复现说明与已知问题
│   └── official/               # 主办方官方文件存档(版权归主办方)
├── scripts/
│   ├── make_class_names.py     # 重新生成类别编号表
│   └── make_head_init.py       # 重建分类头初始化
└── weights/README.md           # 权重下载与校验(不入 git,Release 分发)
```

## 环境

Python 3.11 或 3.12。先按显卡从 [pytorch.org](https://pytorch.org) 安装匹配 CUDA 的 PyTorch 2.8.0 与 torchvision 0.23.0,再装其余依赖:

```bash
python -m pip install -r requirements.txt
```

## 数据准备

依赛事规则「赛事数据仅限用于本次比赛」,本仓库不分发任何赛事数据。使用者自备:

1. **训练图像**:根目录下按 `0000/`、`0001/` … 类别子目录组织;
2. **`data/train_paths.txt` + `data/train_labels.npy`**:官方发布格式(路径清单 90,197 行 + 同序标签);
3. **`data/head_init.npz`**:分类头初始化,由 `scripts/make_head_init.py` 生成(见 [data/README.md](data/README.md));
4. `data/class_names.json` 已随仓库提供(类别编号表,可由脚本重新生成)。

详见 [data/README.md](data/README.md)。

## 训练

```bash
python code/train_s12.py --train-root /path/to/train --output-dir outputs/train
```

自检入口:`--check-deps` / `--check-data` / `--show-config`;完整参数 `--help`。
注意:每 epoch 保存约 353MB checkpoint,30 epoch 约 10.6GB,请预留磁盘。

## 推理与提交打包

```bash
# 默认加载 weights/s12_final.pt(发布权重)
python code/predict_s12.py --test-root /path/to/test --output-dir outputs/predict

# 使用自己重训的权重(注意显式传 --checkpoint,见 Known Issues)
python code/predict_s12.py --test-root /path/to/test \
    --checkpoint outputs/train/s12_final.pt --output-dir outputs/predict
```

- 默认 CPU 可跑(`--device cuda` 加速);输出无表头 `pred_results.csv` 与同名 zip
- GPU 资源紧张时用 `--view-batch 1`(默认即为最小内存配置)

## 权重

| 文件 | 获取 | sha256 |
|---|---|---|
| `clip_pretrained.pt` | [OpenAI 官方 ViT-B-32.pt](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt)(与本仓使用的逐字节一致) | `40d36571…` |
| `s12_final.pt` | [GitHub Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0) | `2d75f27c…` |

`s12_final.pt` 元数据:epoch 30、`used_ema=false`、cosine 头 scale ≈ 17.5831;血统:OpenAI CLIP ViT-B/32 视觉塔在赛题官方训练集上微调(赛事数据本身不分发)。

## 已知问题(复现前必读)

1. **EMA 权重守卫**:推理入口拒载 `used_ema=true` 的 checkpoint;自行重训若终轮选中 EMA,需改用当轮 raw 权重或自行放宽守卫。
2. **命令衔接**:不传 `--checkpoint` 时默认加载发布权重,重训复现务必显式传参。
3. 其余(head_init 来历、in-sample 择优子集等)见 [docs/repro-notes.md](docs/repro-notes.md)。

## 致谢

- [OpenAI CLIP](https://github.com/openai/CLIP)(MIT)——本仓库 `code/third_party/CLIP` 为其未修改副本;
- 大赛主办方与赛题组。

## 许可

自有代码与文档以 [MIT](LICENSE) 发布;`third_party/CLIP` 保留原 MIT 许可;赛事数据与权重声明见 [NOTICE](NOTICE)。
