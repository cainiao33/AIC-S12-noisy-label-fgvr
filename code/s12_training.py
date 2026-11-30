"""Fixed S12 training recipe and execution."""

import copy
import math
import random
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

from s12_training_ops import (
    EMA, EvalDS, TrainDS, advance_batch_rng, apply_drop_path,
    apply_grad_ckpt, build_param_groups, interpolate_pos_embed, soft_ce,
)

S12_RECIPE = {
    "resolution": 448, "epochs": 30, "batch_size": 32,
    "lr_backbone": 3e-5, "llrd": 0.7, "lr_head": 1e-3,
    "weight_decay": 0.05, "warmup_frac": 0.05,
    "label_smoothing": 0.1, "ema_decay": 0.9998,
    "drop_path": 0.2, "random_erasing": 0.25,
    "degrade_p": 0.875, "aug_scale": 0.3,
    "cosine_head": True, "margin": 0.2, "logit_adjust": 1.0,
    "co_teaching": True, "ct_forget_rate": 0.05,
    "ct_warmup_epochs": 1.0, "ct_head_noise": 0.02,
    "ct_protect_small": True, "small_oversample": 4.0,
    "small_frac": 0.5, "seed": 0, "full_data": True,
    "mixup": 0.0, "cutmix": 0.0, "grad_ckpt": True,
    "no_test_ruler": True,
}
CHECKPOINT_ARGS = {"resolution": 448, "cosine_head": True, "subcenters": 0}
REQUIRED_CACHE = ("train_labels.npy", "train_paths.txt", "head_init.npz")


def load_training_cache(data_dir, train_root=None, check_images=False):
    data_dir = Path(data_dir)
    for name in REQUIRED_CACHE:
        if not (data_dir / name).is_file():
            raise ValueError("Missing training cache: " + name)
    labels = np.load(data_dir / "train_labels.npy", allow_pickle=False)
    if labels.shape != (90197,) or labels.dtype.kind not in "iu":
        raise ValueError("Training labels must contain 90197 integer rows")
    labels = labels.astype(np.int64)
    if not np.array_equal(np.unique(labels), np.arange(500)):
        raise ValueError("Training labels must cover classes 0 through 499")
    relative = (data_dir / "train_paths.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(relative) != len(labels):
        raise ValueError("Training path and label row counts differ")
    relative = [p.replace("\\", "/") for p in relative]
    for item in relative:
        path = PurePosixPath(item)
        if path.is_absolute() or len(path.parts) != 2 or ".." in path.parts or ":" in item:
            raise ValueError("Each training path must be a relative class/image path")
    if relative != sorted(set(relative)):
        raise ValueError("Training paths must be unique and sorted by class then filename")
    classes = sorted({PurePosixPath(p).parts[0] for p in relative})
    if classes != [f"{i:04d}" for i in range(500)]:
        raise ValueError("Training class directories must be 0000 through 0499")
    if any(PurePosixPath(p).parts[0] != classes[int(y)] for p, y in zip(relative, labels)):
        raise ValueError("Training path order does not match the cached labels")
    with np.load(data_dir / "head_init.npz", allow_pickle=False) as head:
        W = np.asarray(head["W"], dtype=np.float32)
        b = np.asarray(head["b"], dtype=np.float32)
    if W.shape != (500, 512) or b.shape != (500,):
        raise ValueError("Head initialization must have W[500,512] and b[500]")
    if not np.isfinite(W).all() or not np.isfinite(b).all():
        raise ValueError("Head initialization contains non-finite values")
    paths = relative
    if train_root is not None:
        train_root = Path(train_root).resolve()
        if not train_root.is_dir():
            raise ValueError("The training image root does not exist")
        paths = [str(train_root.joinpath(*PurePosixPath(p).parts)) for p in relative]
        if check_images:
            missing = sum(not Path(p).is_file() for p in paths)
            if missing:
                raise ValueError(f"Training image root is missing {missing} cached images")
    elif check_images:
        raise ValueError("Training requires --train-root or AIC_DATA_ROOT")
    return paths, labels, classes, W, b


def build_training_indices(labels):
    from sklearn.model_selection import train_test_split

    _, validation = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels,
    )
    training = np.arange(len(labels))
    counts = np.bincount(labels, minlength=500)
    small = counts < S12_RECIPE["small_frac"] * np.median(counts)
    rs = np.random.RandomState(S12_RECIPE["seed"] + 7)
    median = float(np.median(counts))
    extra = []
    for c in np.where(small)[0]:
        ratio = min(S12_RECIPE["small_oversample"], math.sqrt(median / max(counts[c], 1)))
        for i in training[labels[training] == c]:
            extra.extend([i] * (int(math.floor(ratio - 1.0)) + int(rs.rand() < (ratio - 1.0) % 1.0)))
    if extra:
        training = np.concatenate([training, np.asarray(extra, dtype=training.dtype)])
    actual = np.bincount(labels[training], minlength=500).astype(np.float64)
    log_prior = np.log(actual / actual.sum()).astype(np.float32)
    return training, validation, small, log_prior


def build_transforms():
    norm = T.Normalize((0.48145466, 0.4578275, 0.40821073),
                       (0.26862954, 0.26130258, 0.27577711))
    train = T.Compose([
        T.RandomResizedCrop(448, scale=(0.3, 1.0), ratio=(0.75, 1.333),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.ToTensor(), norm,
        T.RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
    ])
    validation = T.Compose([
        T.Resize(448, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(448), T.ToTensor(), norm,
    ])
    return train, validation


def head_logits(features, W, scale):
    Wn = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return scale * (features @ Wn.T)


@torch.no_grad()
def probe_losses(visual, W, scale, images, targets, device):
    was = visual.training
    visual.eval()
    with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        features = visual(images)
    visual.train(was)
    features = features.float()
    features = features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logits = head_logits(features, W, scale)
    return -(targets * torch.nn.functional.log_softmax(logits, dim=1)).sum(1)


def keep_count(batch_size, fractional_epoch):
    tau = 0.05 * min(fractional_epoch / max(1.0, 1e-9), 1.0)
    return max(1, int(round(batch_size * (1.0 - tau))))


def train_step(visual, W, scale, optimizer, scaler, head_parameters,
               base_lrs, selection, images, targets, weights, lr_scale, prior_bias, device):
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr * lr_scale
    if selection is not None:
        x, target, weight = images[selection], targets[selection], weights[selection]
    else:
        x, target, weight = images.clone(), targets, weights
    advance_batch_rng(x)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        features = visual(x)
    features = features.float()
    features = features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logits = head_logits(features, W, scale)
    loss_logits = logits + prior_bias - scale * 0.2 * target
    loss = soft_ce(loss_logits, target, weight)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(list(visual.parameters()) + head_parameters, 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach()), logits


@torch.no_grad()
def evaluate(visual, W, scale, loader, labels, device, tag):
    visual.eval()
    correct = []
    bar = tqdm(total=len(labels), desc=tag, unit="img", unit_scale=True,
               dynamic_ncols=True, leave=False)
    for images, indices in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            features = visual(images)
        features = features.float()
        features = features / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
        correct.append(head_logits(features, W, scale).argmax(1).cpu().numpy() == labels[indices.numpy()])
        bar.update(images.shape[0])
    bar.close()
    return float(np.concatenate(correct).astype(np.float64).mean())


def save_checkpoint(path, visual, W, b, scale, epoch, used_ema, classes):
    state = visual.state_dict()
    for name, value in state.items():
        state[name] = value.detach().cpu()
    checkpoint = {
        "visual": state,
        "W": W.detach().cpu(), "b": b.detach().cpu(),
        "s": float(scale.detach().cpu()), "epoch": epoch,
        "args": dict(CHECKPOINT_ARGS), "used_ema": bool(used_ema),
        "classes": list(classes),
    }
    torch.save(checkpoint, path)


def train(options):
    cfg = SimpleNamespace(**S12_RECIPE)
    if options.train_root is None:
        raise ValueError("Training requires --train-root or AIC_DATA_ROOT")
    if not options.clip_weights.is_file():
        raise ValueError("Missing local CLIP pretrained weights")
    paths, labels, classes, initial_W, initial_b = load_training_cache(
        options.data_dir, options.train_root, check_images=True,
    )
    output = options.output_dir
    if output.exists() and any(output.iterdir()):
        raise ValueError("The output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    training, validation, small, prior = build_training_indices(labels)
    train_paths = [paths[i] for i in training]
    validation_paths = [paths[i] for i in validation]
    y_train, y_validation = labels[training], labels[validation]
    weights = np.ones(len(training), np.float32)

    vendor = Path(__file__).resolve().parent / "third_party" / "CLIP"
    sys.path.insert(0, str(vendor))
    import clip

    model, _ = clip.load(str(options.clip_weights), device="cpu", jit=False)
    model.float()
    interpolate_pos_embed(model, cfg.resolution)
    visual = model.visual
    W = torch.tensor(initial_W, dtype=torch.float32, requires_grad=True, device=device)
    b = torch.tensor(initial_b, dtype=torch.float32, requires_grad=True, device=device)
    scale = torch.tensor(W.detach().float().norm(dim=-1).mean(), device=device, requires_grad=True)
    for parameter in visual.parameters():
        parameter.requires_grad = True
    apply_drop_path(visual, cfg.drop_path)
    apply_grad_ckpt(visual)
    visual = visual.to(device)
    visual_b = copy.deepcopy(visual)
    Wb0 = W.detach().clone()
    Wb0 = Wb0 + torch.randn_like(Wb0) * (cfg.ct_head_noise * Wb0.abs().mean())
    W_b = Wb0.contiguous().requires_grad_(True)
    b_b = b.detach().clone().requires_grad_(True)
    scale_b = scale.detach().clone().requires_grad_(True)
    train_transform, validation_transform = build_transforms()
    loader = DataLoader(
        TrainDS(train_paths, y_train, train_transform, cfg.degrade_p, cfg.resolution, weights),
        batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        num_workers=options.num_workers, pin_memory=(device == "cuda"), persistent_workers=False,
        timeout=options.loader_timeout if options.num_workers > 0 else 0,
    )
    validation_loader = DataLoader(
        EvalDS(validation_paths, validation_transform, cfg.resolution),
        batch_size=cfg.batch_size, shuffle=False, num_workers=options.eval_workers,
        pin_memory=False, timeout=options.loader_timeout if options.eval_workers > 0 else 0,
    )
    groups, _ = build_param_groups(visual, cfg.lr_backbone, cfg.llrd, cfg.weight_decay)
    head_parameters = [W, scale]
    groups.append({"params": head_parameters, "lr": cfg.lr_head, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, foreach=None)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    steps_per_epoch = len(loader)
    total = steps_per_epoch * cfg.epochs
    warmup = max(int(total * cfg.warmup_frac), 1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    ema = EMA(visual, cfg.ema_decay)
    ema_W, ema_b, ema_scale = W.detach().clone(), b.detach().clone(), scale.detach().clone()
    groups_b, _ = build_param_groups(visual_b, cfg.lr_backbone, cfg.llrd, cfg.weight_decay)
    head_parameters_b = [W_b, scale_b]
    groups_b.append({"params": head_parameters_b, "lr": cfg.lr_head, "weight_decay": 0.0})
    optimizer_b = torch.optim.AdamW(groups_b, foreach=None)
    base_lrs_b = [group["lr"] for group in optimizer_b.param_groups]
    scaler_b = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    ema_bnet = EMA(visual_b, cfg.ema_decay)
    ema_Wb, ema_bb, ema_scaleb = W_b.detach().clone(), b_b.detach().clone(), scale_b.detach().clone()
    prior_bias = torch.as_tensor(cfg.logit_adjust * prior, device=device)[None, :]
    small_tensor = torch.as_tensor(small, device=device)
    print("S12: 500 classes; all 90197 images participate in training.")
    print("The fixed 20% training subset is an in-sample checkpoint selection measure.")
    print(f"Training rows after small-class oversampling: {len(training)}")
    initial_accuracy = evaluate(visual, W, scale, validation_loader, y_validation, device, "initial")
    print(f"Initial subset accuracy: {initial_accuracy:.4f}")
    step, best = 0, -1.0
    visual.train()
    visual_b.train()
    for epoch in range(1, cfg.epochs + 1):
        correct = seen = 0
        bar = tqdm(total=steps_per_epoch, desc=f"epoch {epoch}/{cfg.epochs}", unit="it", dynamic_ncols=True)
        for images, yy, weight in loader:
            lr_scale = ((step + 1) / warmup if step < warmup else
                        0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1))))
            images = images.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True).float()
            targets = torch.full((yy.size(0), 500), cfg.label_smoothing / 500, device=device)
            targets.scatter_(1, yy[:, None], 1.0 - cfg.label_smoothing + cfg.label_smoothing / 500)
            keep = keep_count(images.size(0), step / max(steps_per_epoch, 1))
            loss_a = probe_losses(visual, W, scale, images, targets, device)
            loss_b = probe_losses(visual_b, W_b, scale_b, images, targets, device)
            selection_a = selection_b = None
            if keep < images.size(0):
                protected = small_tensor[yy]
                loss_a = loss_a.masked_fill(protected, float("-inf"))
                loss_b = loss_b.masked_fill(protected, float("-inf"))
                selection_a = torch.argsort(loss_b)[:keep]
                selection_b = torch.argsort(loss_a)[:keep]
            loss, logits = train_step(
                visual, W, scale, optimizer, scaler, head_parameters, base_lrs,
                selection_a, images, targets, weight, lr_scale, prior_bias, device,
            )
            train_step(
                visual_b, W_b, scale_b, optimizer_b, scaler_b, head_parameters_b, base_lrs_b,
                selection_b, images, targets, weight, lr_scale, prior_bias, device,
            )
            ema.update(visual)
            with torch.no_grad():
                ema_W.mul_(cfg.ema_decay).add_(W.detach(), alpha=1 - cfg.ema_decay)
                ema_b.mul_(cfg.ema_decay).add_(b.detach(), alpha=1 - cfg.ema_decay)
                ema_scale.mul_(cfg.ema_decay).add_(scale.detach(), alpha=1 - cfg.ema_decay)
            ema_bnet.update(visual_b)
            with torch.no_grad():
                ema_Wb.mul_(cfg.ema_decay).add_(W_b.detach(), alpha=1 - cfg.ema_decay)
                ema_bb.mul_(cfg.ema_decay).add_(b_b.detach(), alpha=1 - cfg.ema_decay)
                ema_scaleb.mul_(cfg.ema_decay).add_(scale_b.detach(), alpha=1 - cfg.ema_decay)
            step += 1
            used_labels = yy[selection_a] if selection_a is not None else yy
            correct += (logits.argmax(1) == used_labels).sum().item()
            seen += used_labels.numel()
            bar.update(1)
            if step % 20 == 0:
                bar.set_postfix_str(f"loss={loss:.3f} acc={correct / seen:.3f} lr={optimizer.param_groups[-1]['lr']:.1e}")
        bar.close()
        raw_accuracy = evaluate(visual, W, scale, validation_loader, y_validation, device, "current")
        ema_accuracy = evaluate(ema.shadow, ema_W, ema_scale, validation_loader, y_validation, device, "ema")
        visual.train()
        visual_b.train()
        used_ema = ema_accuracy > raw_accuracy
        chosen = (ema.shadow, ema_W, ema_b, ema_scale) if used_ema else (visual, W, b, scale)
        accuracy = ema_accuracy if used_ema else raw_accuracy
        save_checkpoint(output / f"ckpt_ep{epoch:02d}.pt", *chosen, epoch, used_ema, classes)
        if accuracy > best:
            best = accuracy
            save_checkpoint(output / "ckpt_best.pt", *chosen, epoch, used_ema, classes)
        if epoch == cfg.epochs:
            save_checkpoint(output / "s12_final.pt", *chosen, epoch, used_ema, classes)
        print(f"Epoch {epoch:02d}: current={raw_accuracy:.4f} ema={ema_accuracy:.4f} used_ema={used_ema}")
    print("Final checkpoint: " + str(output / "s12_final.pt"))
