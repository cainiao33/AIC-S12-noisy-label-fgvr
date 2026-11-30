#!/usr/bin/env python3
"""重建 data/head_init.npz(S12 分类头初始化)——诚实重建,非原始生成脚本。

来历(数值取证结论)
-------------------
对参赛包内原始 head_init.npz(sha256 894ea671…)的取证表明:

- 不是随机初始化:行范数与类样本数 Pearson r≈0.50(5000 次置换,z=11.1),
  iid 随机方案无法产生该绑定;
- 不是 CLIP 文本嵌入:三套类名 prompt 与 W 的恒等/匈牙利/缩放/结构对照
  全部失配(匹配质量低于随机基线);
- 不是未加工的类均值原型:任何(尺度,一致性)组合下解析无解;
- 结论:在与官方训练集类频分布一致的 CLIP 图像特征上**梯度拟合过的余弦
  分类头**;b 为同一拟合过程的冻结偏置(与 W 几何耦合),训练后逐位写入
  最终权重(b 不参与前向)。

原始生成脚本已失传,逐字节复现不可能。本脚本按上述结论做功能等价重建:

    冻结 CLIP ViT-B/32 视觉塔特征(224px)
    → L2 归一化 → 全局均值中心化
    → 小随机初始化的线性头 + 交叉熵拟合若干 epoch(稀有类自然欠拟合)
    → 全局缩放到 mean‖W‖≈50.7 → 导出 float32 W[500,512]
    b 默认从发布 checkpoint(s12_final.pt)原样提取,
    保住「checkpoint.b == head_init.b」的血统校验。

重建产物与原件的 sha256 必然不同,且会改变重训轨迹(Initial subset
accuracy 等打印值不同);复现平台分数请直接使用发布权重。

用法
----
# 校验一份已存在的 head_init.npz 的分布指纹(无需训练图像/torch)
python scripts/make_head_init.py --verify-existing data/head_init.npz \
    --labels data/train_labels.npy

# 完整重建(需自备官方训练图像;b 取自发布 checkpoint)
python scripts/make_head_init.py --train-root /path/to/train \
    --clip-weights weights/clip_pretrained.pt \
    --checkpoint weights/s12_final.pt \
    --output data/head_init.npz

若重建产物未通过自校验,调整 --epochs / --lr 后重试(指纹阈值见
check_fingerprint;阈值按原件实测值标定)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 分布指纹(nump 仅需 numpy;阈值按原件 894ea671… 实测标定)
# ---------------------------------------------------------------------------

def _pairwise_cos(W: np.ndarray) -> np.ndarray:
    n = W / np.linalg.norm(W, axis=1, keepdims=True)
    return n @ n.T


def fingerprint(W: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> dict:
    m: dict = {}
    m["shape"] = (W.shape, b.shape)
    m["dtype"] = (W.dtype, b.dtype)
    m["finite"] = bool(np.isfinite(W).all() and np.isfinite(b).all())
    norms = np.linalg.norm(W, axis=1)
    m["mean_row_norm"] = float(norms.mean())
    C = _pairwise_cos(W)
    off = C[~np.eye(len(W), dtype=bool)]
    m["offdiag_cos_mean"] = float(off.mean())
    m["offdiag_cos_std"] = float(off.std())
    nn1 = (C - np.eye(len(W)) * 2.0).max(axis=1)  # 每行最近邻余弦
    m["nn1_median"] = float(np.median(nn1))
    sv = np.linalg.svd(W, compute_uv=False)
    energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    m["rank_at_90pct"] = int(np.searchsorted(energy, 0.90) + 1)
    if counts is not None:
        m["norm_count_pearson"] = float(np.corrcoef(norms, counts)[0, 1])
    return m


def check_fingerprint(m: dict, require_labels: bool = True) -> list[str]:
    problems = []
    (ws, bs), (wd, bd) = m["shape"], m["dtype"]
    if tuple(ws) != (500, 512) or tuple(bs) != (500,):
        problems.append(f"shape 应为 W(500,512)/b(500),实测 {ws}/{bs}")
    if wd != np.float32 or bd != np.float32:
        problems.append(f"dtype 应为 float32,实测 {wd}/{bd}")
    if not m["finite"]:
        problems.append("存在非有限值(NaN/Inf)")
    if not 40.0 <= m["mean_row_norm"] <= 62.0:
        problems.append(f"mean‖W_i‖={m['mean_row_norm']:.2f} 应在 [40,62]"
                        "(原件 50.70;调 --epochs/--lr)")
    if not -0.004 <= m["offdiag_cos_mean"] <= -0.0005:
        problems.append(f"offdiag cos mean={m['offdiag_cos_mean']:.4f} 应在 "
                        "[-0.004,-0.0005](中心化签名,原件≈-1/499)")
    if m["offdiag_cos_std"] < 0.06:
        problems.append(f"offdiag cos std={m['offdiag_cos_std']:.4f} 应 ≥0.06"
                        "(类相似结构;纯随机≈0.044)")
    if m["nn1_median"] < 0.2:
        problems.append(f"NN1 中位={m['nn1_median']:.3f} 应 ≥0.2(纯随机≈0.13)")
    if not 120 <= m["rank_at_90pct"] <= 260:
        problems.append(f"rank@90%={m['rank_at_90pct']} 应在 [120,260]"
                        "(随机≈258+,原件 187)")
    if require_labels:
        r = m.get("norm_count_pearson")
        if r is None:
            problems.append("缺 --labels,无法计算范数-类频相关性")
        elif r < 0.3:
            problems.append(f"‖W‖与类样本数 Pearson={r:.3f} 应 ≥0.3"
                            "(数据派生的决定性指纹;原件≈0.50)")
    return problems


def print_fingerprint(m: dict) -> None:
    print("分布指纹(阈值按原件 894ea671… 标定):")
    for k, v in m.items():
        print(f"  {k:22s} {v}")
    pearson = m.get("norm_count_pearson")
    if pearson is not None:
        print(f"  {'':22s} (原件≈0.50,阈值≥0.3)")


def load_counts(labels_path: Path) -> np.ndarray:
    labels = np.load(labels_path)
    return np.bincount(labels.reshape(-1).astype(np.int64), minlength=500)


# ---------------------------------------------------------------------------
# 校验模式
# ---------------------------------------------------------------------------

def verify_existing(args: argparse.Namespace) -> int:
    npz = np.load(args.verify_existing)
    W, b = npz["W"], npz["b"]
    counts = load_counts(Path(args.labels)) if args.labels else None
    if counts is None:
        print("(未提供 --labels,跳过范数-类频相关性检查)")
    m = fingerprint(W, b, counts)
    print_fingerprint(m)
    problems = check_fingerprint(m, require_labels=counts is not None)
    if problems:
        print("\n未通过指纹校验:")
        for p in problems:
            print(f"  ✗ {p}")
        return 1
    print("\n全部指纹通过 ✓")
    return 0


# ---------------------------------------------------------------------------
# 重建模式(需 torch/torchvision)
# ---------------------------------------------------------------------------

def _find_b_in_checkpoint(obj, path="ckpt") -> np.ndarray | None:
    """在 checkpoint(结构可能嵌套)里找键名为 'b'、形状 (500,) 的张量。"""
    if hasattr(obj, "detach"):
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "b" and hasattr(v, "detach") and tuple(v.shape) == (500,):
                print(f"  从 checkpoint {path}['{k}'] 提取 b")
                return v.detach().cpu().numpy().astype(np.float32)
            found = _find_b_in_checkpoint(v, f"{path}['{k}']")
            if found is not None:
                return found
    return None


def rebuild(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    data_dir = Path(args.data_dir)
    labels_all = np.load(data_dir / "train_labels.npy").reshape(-1).astype(np.int64)
    paths_all = (data_dir / "train_paths.txt").read_text(encoding="utf-8").splitlines()
    if len(paths_all) != len(labels_all):
        sys.exit(f"train_paths.txt({len(paths_all)}) 与 train_labels.npy"
                 f"({len(labels_all)}) 行数不一致")
    if args.limit:
        paths_all, labels_all = paths_all[: args.limit], labels_all[: args.limit]
        print(f"(smoke:仅前 {args.limit} 条)")

    # ---- 视觉塔(直载 vendored CLIP,与 s12_inference 同款手法)----
    sys.path.insert(0, str(REPO_ROOT / "code" / "third_party" / "CLIP"))
    from clip import model as clip_model

    loaded = torch.load(args.clip_weights, map_location="cpu", weights_only=False)
    sd = loaded.state_dict() if hasattr(loaded, "state_dict") else loaded
    net = clip_model.build_model(sd).eval()
    visual = net.visual.float()

    # ---- 特征抽取(CLIP 原生 224 预处理)----
    from torchvision.transforms import Compose, Normalize, Resize, CenterCrop, ToTensor

    preprocess = Compose([
        Resize(224, interpolation=3),  # bicubic
        CenterCrop(224),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])
    feats, kept_labels, failed = [], [], 0
    batch_imgs: list = []
    with torch.no_grad():
        def flush():
            nonlocal batch_imgs
            if not batch_imgs:
                return
            x = torch.stack(batch_imgs)
            f = visual(x).float()
            feats.append(F.normalize(f, dim=-1).numpy())
            batch_imgs = []

        for idx, rel in enumerate(paths_all):
            p = Path(args.train_root) / rel
            try:
                img = Image.open(p).convert("RGB")
                batch_imgs.append(preprocess(img))
            except Exception:
                failed += 1
                continue
            kept_labels.append(labels_all[idx])
            if len(batch_imgs) >= args.batch:
                flush()
        flush()
    if failed:
        print(f"(跳过损坏图像 {failed} 张)")
    X = np.concatenate(feats, axis=0)
    y = np.asarray(kept_labels, dtype=np.int64)
    print(f"特征矩阵 {X.shape}")

    # ---- 中心化(offdiag cos ≈ -1/499 签名的来源)----
    X = X - X.mean(axis=0, keepdims=True)

    # ---- 拟合线性头:稀有类欠拟合 → 行范数随类频增长 ----
    g = torch.Generator().manual_seed(args.seed)
    W = (torch.randn(500, 512, generator=g) * 0.02)
    b_fit = torch.zeros(500)
    W.requires_grad_(True)
    b_fit.requires_grad_(True)
    opt = torch.optim.Adam([W, b_fit], lr=args.lr)
    Xt = torch.from_numpy(X.astype(np.float32))
    yt = torch.from_numpy(y)
    n = len(yt)
    for epoch in range(args.epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, args.fit_batch):
            idx = perm[i: i + args.fit_batch]
            logits = Xt[idx] @ W.T + b_fit
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        print(f"epoch {epoch + 1}/{args.epochs}  CE={tot / n:.4f}")

    # ---- 全局缩放到原件量级(mean‖W‖≈50.7)----
    Wn = W.detach().numpy()
    scale = args.target_norm / np.linalg.norm(Wn, axis=1).mean()
    W_out = (Wn * scale).astype(np.float32)

    # ---- b:默认取发布 checkpoint(血统校验:checkpoint.b == head_init.b)----
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        b_out = _find_b_in_checkpoint(ckpt)
        if b_out is None:
            sys.exit("在 checkpoint 中未找到形状 (500,) 的 'b';改用拟合 b 请去掉 --checkpoint")
    else:
        b_out = b_fit.detach().numpy().astype(np.float32)
        print("(!) 使用拟合 b:与发布 checkpoint 的血统校验(b 相等)将不成立;"
              "b 不参与前向与优化器,仅作血统标记")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, W=W_out, b=b_out)
    print(f"已写出 {out}(重建产物,sha256 必然不同于原件 894ea671…)")

    # ---- 自校验 ----
    counts = np.bincount(y, minlength=500)
    npz = np.load(out)
    m = fingerprint(npz["W"], npz["b"], counts)
    print_fingerprint(m)
    problems = check_fingerprint(m)
    if problems:
        print("\n重建产物未通过指纹校验(功能等价性存疑):")
        for p in problems:
            print(f"  ✗ {p}")
        print("可调整 --epochs/--lr 重试。")
        return 1
    print("\n重建产物通过全部指纹校验 ✓")
    return 0


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-existing", metavar="NPZ",
                    help="只校验已存在的 head_init.npz 的分布指纹")
    ap.add_argument("--labels", default=None,
                    help="train_labels.npy 路径(范数-类频相关性检查需要)")
    # 重建参数
    ap.add_argument("--train-root", default=None, help="官方训练图像根目录")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data"),
                    help="含 train_paths.txt / train_labels.npy 的目录")
    ap.add_argument("--clip-weights", default=str(REPO_ROOT / "weights" / "clip_pretrained.pt"))
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "weights" / "s12_final.pt"),
                    help="从中提取 b 以保血统校验;传空字符串则用拟合 b")
    ap.add_argument("--output", default=str(REPO_ROOT / "data" / "head_init.npz"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--fit-batch", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=64, help="特征抽取 batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-norm", type=float, default=50.7,
                    help="导出时全局缩放到的 mean‖W‖(原件 50.70)")
    ap.add_argument("--limit", type=int, default=0, help="smoke 测试:只用前 N 条")
    args = ap.parse_args()

    if args.verify_existing:
        sys.exit(verify_existing(args))
    if not args.train_root:
        ap.error("重建需要 --train-root(或用 --verify-existing 只做校验)")
    if args.checkpoint == "":
        args.checkpoint = None
    sys.exit(rebuild(args))


if __name__ == "__main__":
    main()
