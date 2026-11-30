# weights/ 目录说明

本目录的两个权重均**不入 git**(GitHub 单文件 100MB 硬限),获取方式如下。

## clip_pretrained.pt(OpenAI 官方原件,不随仓库分发)

它与我们使用的 OpenAI 官方 `ViT-B-32.pt` **逐字节一致**,无需从本仓库获取:

- 下载: https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
- sha256: `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`(即 URL 路径段)
- 放置: `weights/clip_pretrained.pt`

## s12_final.pt(本团队微调权重,经 GitHub Release 分发)

- 下载: [Release v1.0.0](https://github.com/cainiao33/AIC-S12-noisy-label-fgvr/releases/tag/v1.0.0)
- sha256: `2d75f27c4b349e8b347beff6e22b3b1c57378090d2fa4c5299be34343eabfcec`
- checkpoint 元数据: epoch 30、`used_ema=false`、cosine 头 scale s≈17.5831、W `[500,512]`
- 血统: 基于 OpenAI CLIP ViT-B/32,在赛题官方训练集上对视觉塔全量微调 30 epoch
  (配方见 docs/method.md);赛事数据本身不随本仓库或 Release 分发
- 放置: `weights/s12_final.pt`

## 校验

```bash
sha256sum weights/*.pt
```
