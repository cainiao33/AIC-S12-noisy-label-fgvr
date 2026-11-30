# S12 技术方法

> 面向噪声标签数据的细粒度图像识别鲁棒微调 —— 第八届全球校园人工智能算法精英大赛算法挑战赛道 S12,全国总决赛二等奖作品。

## 1. 赛题与评测

- 任务:500 类(编号 `0000`..`0499`)细粒度图像分类,评测 top-1 accuracy。
- 赛题与规则:<https://www.aicomp.cn/tracks/tracks-1/3714.html>(章程:<https://www.aicomp.cn/bylaws>;官方文件存档见 [official/](official/))
- 数据:训练 90,197 张(**标签含噪声**),测试 49,857 张;特征维度 512。
- 约束:骨干网络限定 CLIP ViT-B/32;部分测试图像存在压缩/分辨率退化。

## 2. 总体架构

```
训练图像 ──增强──> CLIP ViT-B/32 视觉塔(448px,全量微调)
                        │ L2 归一化特征 [B,512]
                        ▼
              余弦分类头 W[500,512](可学习 scale,margin 0.2)
                        │ + 训练期 logit adjustment
                        ▼
              co-teaching 双网互选样本(噪声标签过滤)
                        │
              小类保护 + sqrt 封顶过采样(长尾平衡)

测试图像 ──> 448/544 双分辨率 × 10 视角 ──特征加权融合──> 余弦头 ──> argmax
```

核心思路:**用一个"干净头"网络(A)与一个"扰动头"网络(B)互相为对方挑选小损失样本**,实现噪声标签过滤;同时以余弦头 + logit adjustment 处理长尾,以多视角特征融合吸收测试图像的退化。

## 3. 训练配方(S12_RECIPE,固定)

`448px / 30 epoch / batch 32 / seed 0`,硬编码于 `code/s12_training.py` 的 `S12_RECIPE`。

### 3.1 主干与输入

- 仅取 CLIP **视觉塔**全量微调(文本塔不参与);224px 预训练的位置嵌入经 bicubic 插值到 448px 的 `14×14`。
- fp16 混合精度(AMP + GradScaler)、gradient checkpointing、随深度线性 DropPath(0 → 0.2)、梯度裁剪 1.0。

### 3.2 噪声标签:co-teaching 双网

- A 网分类头直接以 `W` 为初值;B 网头为 `W + 0.02·mean|W|·randn`(同源、微扰)。
- 每个 step 两网各做一次 `no_grad` 前向探测,按对方网络的损失升序取前 95% 样本交叉训练:
  `selection_a = argsort(loss_b)[:keep]`。
- 遗忘率 `keep_ratio=0.05`,在第一个 epoch 内从 0 线性爬升(早期标签尚可信,少丢弃)。
- 两网拥有独立的 AdamW / GradScaler / EMA(0.9998)。

### 3.3 长尾:小类保护与过采样

- 小类(样本数 < 0.5×中位数)的样本 loss 置 `-inf`,**永不因噪声过滤被丢弃**。
- 过采样倍率 `min(4, sqrt(median/count))`。

### 3.4 分类头与损失

- 余弦头:特征与权重均 L2 归一化后内积;可学习 scale(初值 ≈ 头初始化行范数均值 50.7,训练终值 17.583)。
- 目标类 margin 0.2:`loss_logits = logits + prior_bias − scale·0.2·target`。
- 训练期 logit adjustment:`prior_bias = −τ·log(过采样后实际类频)`,`τ=1.0`。
- label smoothing 0.1。`b` 向量不参与前向与优化器,仅写入 checkpoint 作血统校验。

### 3.5 优化与调度

- 层级学习率衰减 LLRD 0.7:浅层(conv1/cls/pos/ln_pre)`3e-5·0.7^13 ≈ 2.9e-7`,末层 `3e-5`,分类头 `1e-3`(无 weight decay)。
- backbone weight decay 0.05,仅作用于 ≥2 维参数。
- 5% warmup + cosine 衰减。

### 3.6 数据增强

- RandomResizedCrop(448, scale 0.3–1.0)+ 水平翻转 + RandomErasing(0.25)。
- **JPEG 退化模拟**(p=0.875,对齐赛方退化分布):长边缩放到 `{440,470,500,500,530}` 后以 JPEG 质量 65–85 重编码。
- mixup / cutmix 关闭(细粒度任务上混叠类别有害)。

### 3.7 模型选择与交付

- 全部 90,197 张(含过采样重复行)参与训练。
- 固定 20% 分层子集(`random_state=42`)仅用于逐 epoch 在 raw 与 EMA 权重间择优保存 `ckpt_best`(该子集包含于训练集,属 in-sample 监控)。
- 最终交付:`epoch 30` 的 **A 网 raw 权重**(`used_ema=false`)。

## 4. 推理:双分辨率多视角特征融合

`code/predict_s12.py` 默认 CPU 可跑(CPU 下设 `MKL_THREADING_LAYER=SEQUENTIAL` 避免双 OpenMP 冲突);`--device cuda` 可加速。

### 4.1 视角定义

每张测试图在 **448 与 544 两档分辨率**下各产生 10 个视角:

| 视角 | 变换 | 权重 |
|---|---|---|
| `orig` | Resize + CenterCrop | 1 |
| `mild_0..4` | RandomResizedCrop(scale 0.70–1.00, ratio 0.85–1.18)+ 翻转 | 1 |
| `center_0..3` | 中心裁剪 0.85 / 0.70 / 0.55 / 0.40 | **3**(抗退化) |

位置嵌入按分辨率二次插值:`14×14`(448)/ `17×17`(544)。

### 4.2 融合协议与数值

1. 每视角特征先量化为 **float16** 再转回 float32(精确复刻提交时的数值路径);
2. 逐视角 L2 归一化;
3. 分辨率内按上表权重加权平均后归一化;
4. 两分辨率 50/50 等权融合后归一化;
5. 同一余弦头出 raw logits,argmax 为预测。

全程 float32、无 autocast。特征池以 fp16 memmap 落盘(每分辨率约 510MB,临时目录置于输出目录内,用后即删);加载失败的图像记零向量并按分辨率计数上报。

### 4.3 确定性与复现通道

- 逐图独立播种 `torch.manual_seed(seed·1000003 + index)`,视角结果与 worker 数 / batch 大小无关,完全确定。
- 自证通道:`--pool-448/--pool-544` + `--reference-logits` 走 `verify_saved_pools`,在 CPU 上纯数学复算融合 logits 并与参考逐批比对(rtol 1e-5 / atol 2e-5 + argmax 一致性)——用于证明管线能重算出提交分数。

## 5. 成绩

- 平台报告:**77.13953114964676**(状态 DONE,49,857 行 × 500 类),对应本仓库 `s12_final.pt` 权重与上述推理管线,可复算。
- 提交 zip sha256:`ebfbb54da1c5e474b7490530026b0fb0448a2d95f307f77c1b4cb3cbc6236fa8`。
- 最终获**全国总决赛二等奖**。

## 6. 已知局限

见 [repro-notes.md](repro-notes.md) 的「已知问题」一节(EMA 权重守卫、命令衔接、头初始化来历等)。
