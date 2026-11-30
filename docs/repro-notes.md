# 复现说明与已知问题

## 与参赛提交包的关系

本仓库的 `code/` 目录(含 `third_party/CLIP`)与参赛作品包**逐字节一致**,完整哈希:

| 文件 | sha256 |
|---|---|
| `code/train_s12.py` | `4bc4df5bb80d1f17ae6fb6658e0c4bb028d3d5d83c81bd5a8c8833b91e72e794` |
| `code/predict_s12.py` | `f08183626b57032e0f459f2214e0887f0df2894d580bae3bd0cba01aa1669d27` |
| `code/s12_training.py` | `c2f59a8db166c223dabb8ae53566a4d2bb1aa021a6e237af06cf9bb20231eec3` |
| `code/s12_training_ops.py` | `aa7ab3910e5655e309926856073f6f7e06ea424b4deae68977a76797f3309508` |
| `code/s12_inference.py` | `7991a83bff2e0b7b4a6757034d9e24aeb23824e1c56d16e16c4714ef9f99be97` |
| `data/head_init.npz`(原包内) | `894ea671dbdbce9d43e9a382e23f4fcffacce2e4840e389e036b7e14a82f8cd3` |
| `weights/s12_final.pt`(Release) | `2d75f27c4b349e8b347beff6e22b3b1c57378090d2fa4c5299be34343eabfcec` |
| `weights/clip_pretrained.pt`(官方原件) | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |

对参赛包的**非代码差异**(均为文档/打包层面,不影响上面代码哈希):

1. `requirements.txt` 增加 `packaging`——vendored CLIP 的 `clip.py` 顶部
   `from packaging import version` 依赖它,而 torch 2.8.0 不传递安装该包;
   不加则干净环境里训练入口的依赖自检(`--check-deps`)会失败。
   (提交包的环境恰好已含此包,故原 requirements 未暴露问题。)
2. `requirements.txt` 移除 `scipy`——本仓库代码与 vendored CLIP 均未使用。
3. 赛事数据派生文件(`train_paths.txt`/`train_labels.npy`/`head_init.npz`)
   依规则不再分发,改由使用者自备 + 脚本重建(见 data/README.md)。
4. `data/class_names.json` 行尾由 CRLF 规范化为 LF(内容逐字节一致,
   `scripts/make_class_names.py` 可完整再生)。
5. 主办方的赛题说明与半决赛提交要求两份 PDF 以 `docs/official/` 归档
   (ASCII 文件名;版权归主办方,非商业复现参考,官方在线版本见 README 链接)。

## 已知问题(复现前必读)

### 1. 推理入口拒绝 `used_ema=true` 的 checkpoint

训练器每 epoch 会在 raw 与 EMA 权重间按 20% 子集精度择优,把选中者连同
`used_ema` 标志写入 `s12_final.pt`;而推理加载器(`s12_inference.load_model`)
硬性要求 `used_ema == false`,否则抛 `ValueError`。

- 发 布 权 重:恰好 epoch 30 时 raw 更优(`used_ema=false`),可直接被加载。
- 自 行 重 训:若你的训练在最后一轮选中 EMA,产出的最终权重会被默认推理入口拒载。
  处理:改用当轮 raw 权重,或自行放宽该守卫(改动自担)。
- 同类校验:位置嵌入形状须为 `(197,768)`(即 448px checkpoint)、
  类别表须为 500 个四位编号。

### 2. 训练与推理命令的衔接

`predict_s12.py` 不传 `--checkpoint` 时默认加载 `weights/s12_final.pt`
(即发布权重)。若要用**自己重训**的权重复现成绩,必须显式传:

```bash
python code/predict_s12.py --test-root /path/to/test \
    --checkpoint outputs/train/s12_final.pt \
    --output-dir outputs/predict
```

### 3. 磁盘占用

训练每 epoch 保存一个约 353MB 的 checkpoint,30 epoch 约 **10.6GB**,
请为 `--output-dir` 预留空间。

### 4. 20% 验证子集在训练集内

逐 epoch 择优所用的 20% 分层子集来自训练集本身(in-sample),
它只影响"存哪个 checkpoint",不影响梯度。对外成绩可信度以平台提交分为准。

### 5. head_init.npz 的来历(取证结论)

原始生成脚本在团队所有机器上均已失传。对原件(sha256 `894ea671…`)的数值取证结论:

| 假说 | 判定 | 关键证据 |
|---|---|---|
| 随机初始化 | **排除** | 行范数与类样本数 Pearson r=0.501(置换 z=11.1);行间最近邻余弦结构(iid 随机联合概率≈10⁻⁹⁴⁷) |
| CLIP 文本嵌入 | **排除** | 三套类名 prompt 的恒等/匈牙利/缩放/结构六重对照全部失配,匹配质量低于随机基线 |
| 类均值原型(聚合) | **排除** | 任何(尺度 k,一致性 c)组合下解析无解;采样噪声的符号与观测相反 |
| 官方训练集上梯度拟合的头 | **成立** | 范数-类频强相关是梯度累积的签名;行间 cos≈-1/499 指向中心化特征 |

血统链数值(取证实测,与 `audit` 交叉一致):head_init.W → s12_final.pt 头的行向余弦中位 **0.9845**;b **逐位相等**;scale **50.70 → 17.58**。另:半决赛 77.92 线(`s12_head_init_v01`)用的是另一份再生成的 head_init(sha `d6180993…`),证明存在再生成流程,但两版生成脚本均未留存。

**对使用者的含义**:

1. `scripts/make_head_init.py` 是**功能等价重建**(带按原件标定的分布指纹自校验,原件实测全过),不是原始生成脚本;
2. 重建 W 会改变训练轨迹(`Initial subset accuracy` 等打印值不同,终值非逐位一致)——复现平台分请直接用发布权重;
3. b 默认从发布 checkpoint 提取(与原件逐位相等),保住血统校验 `checkpoint.b == head_init.b`;
4. 数值上无法区分「团队自产」与「主办方提供的同类产物」(若后者同样基于官方训练集)。

## 成绩校验流程

1. 下载 Release 资产 `s12_final.pt`,`sha256sum` 比对 `2d75f27c…`;
2. 按 OpenAI 官方链接下载 `ViT-B-32.pt`,比对 `40d36571…`;
3. 自备官方测试图像,运行推理(命令见 README);
4. 产出 `pred_results.csv`(无表头,49,857 行,四位类别)与同名 zip;
5. (可选)如持有当时提交的参考 logits,可用 `--reference-logits`
   走 `verify_saved_pools` 通道在 CPU 上逐批复算比对。
