"""S12 inference: CLIP ViT-B/32, ten views at 448 and 544 pixels.

For each resolution, quantize raw features to float16, restore float32,
normalize each view, take weights (1,1,1,1,1,1,3,3,3,3), and normalize.
Normalize the mean of both resolution features, then apply the cosine head
and raw argmax. All forward operations use float32 without autocast.
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

VIEW_NAMES = ("orig", "mild0", "mild1", "mild2", "mild3", "mild4",
              "cc085", "cc070", "cc055", "cc040")
VIEW_WEIGHTS = np.asarray((1, 1, 1, 1, 1, 1, 3, 3, 3, 3), dtype=np.float32)
RESOLUTIONS = (448, 544)
FEATURE_DIM = 512
NUM_CLASSES = 500
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CODE_DIR = Path(__file__).resolve().parent


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def aggregate_views(features, view_names=VIEW_NAMES):
    """features has shape (views, images, 512); retain pool float16 rounding."""
    names = list(view_names)
    if len(names) != len(VIEW_NAMES) or set(names) != set(VIEW_NAMES):
        raise ValueError("The pool must contain every S12 view exactly once.")
    idx = [names.index(n) for n in VIEW_NAMES]
    selected = np.asarray(features[idx], dtype=np.float16).astype(np.float32)
    acc = np.tensordot(VIEW_WEIGHTS, l2(selected), axes=(0, 0)) / VIEW_WEIGHTS.sum()
    return l2(acc)


def cosine_logits(features, W, s):
    W = np.asarray(W, dtype=np.float32)
    if W.shape != (NUM_CLASSES, FEATURE_DIM):
        raise ValueError("S12 requires W with shape (500, 512).")
    scale = float(s)
    if not np.isfinite(W).all() or not math.isfinite(scale) or scale <= 0:
        raise ValueError("The cosine head must contain finite weights and a positive scale.")
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    return scale * (features @ Wn.T)


def fuse_pools(features_448, features_544, W, s,
               names_448=VIEW_NAMES, names_544=VIEW_NAMES):
    low = aggregate_views(features_448, names_448)
    high = aggregate_views(features_544, names_544)
    fused = l2((low + 1.0 * high) / (1.0 + 1.0))
    return cosine_logits(fused, W, s)


def resize_positional_embedding(old, grid_size):
    """Keep the class token and bicubically interpolate only the spatial grid."""
    import torch
    import torch.nn.functional as functional
    width = old.shape[1]
    old_grid = math.isqrt(old.shape[0] - 1)
    if old_grid * old_grid != old.shape[0] - 1:
        raise ValueError("The positional embedding must have a square spatial grid.")
    if old_grid == grid_size:
        return old
    cls_pe, grid = old[:1].float(), old[1:].float()
    grid = grid.reshape(old_grid, old_grid, width).permute(2, 0, 1).unsqueeze(0)
    grid = functional.interpolate(grid, size=(grid_size, grid_size),
                                  mode="bicubic", align_corners=False)
    grid = grid.squeeze(0).permute(1, 2, 0).reshape(grid_size * grid_size, width)
    return torch.cat([cls_pe, grid], 0).to(old.dtype)


def _visual_class():
    """Load the packaged CLIP visual implementation without tokenizer imports."""
    path = CODE_DIR / "third_party" / "CLIP" / "clip" / "model.py"
    if not path.is_file():
        raise FileNotFoundError("Missing code/third_party/CLIP/clip/model.py")
    name = "_s12_clip_visual"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].VisionTransformer


def load_model(checkpoint, device="cpu"):
    """Required checkpoint keys: visual, W, s, classes; b is unused."""
    import torch
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    missing = {"visual", "W", "s", "classes"}.difference(ck)
    if missing:
        raise ValueError("Missing checkpoint keys: " + ", ".join(sorted(missing)))
    if ck.get("used_ema", False):
        raise ValueError("The S12 checkpoint must have used_ema=false.")
    state = ck["visual"]
    if tuple(state["positional_embedding"].shape) != (197, 768):
        raise ValueError("S12 requires a 448-pixel checkpoint positional embedding.")
    classes = list(ck["classes"])
    if (len(classes) != NUM_CLASSES or len(set(classes)) != NUM_CLASSES
            or any(not isinstance(c, str) or len(c) != 4 or not c.isdigit() for c in classes)):
        raise ValueError("classes must contain 500 distinct four-digit labels in head-row order.")
    W = ck["W"].detach().cpu().numpy().astype(np.float32)
    s = float(np.float32(ck["s"]))
    cosine_logits(np.zeros((1, FEATURE_DIM), np.float32), W, s)
    visual = _visual_class()(input_resolution=224, patch_size=32, width=768,
                             layers=12, heads=12, output_dim=FEATURE_DIM).float()
    visual.positional_embedding = torch.nn.Parameter(
        resize_positional_embedding(visual.positional_embedding.detach(), 448 // 32))
    visual.input_resolution = 448
    visual.load_state_dict(state, strict=True)
    base_position = visual.positional_embedding.detach().clone()
    visual = visual.to(device).eval()
    visual.requires_grad_(False)
    return visual, base_position, W, s, classes


def list_images(test_root):
    root = Path(test_root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = [p for p in sorted(root.iterdir(), key=lambda p: p.name)
             if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not paths:
        raise ValueError("No supported images found in --test-root.")
    return paths


def center_crop_ratio(image, ratio):
    width, height = image.size
    cw, ch = max(1, int(round(width * ratio))), max(1, int(round(height * ratio)))
    left, top = (width - cw) // 2, (height - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


class ImageViews:
    """Index-based seeding makes views independent of workers and batch size."""
    def __init__(self, paths, resolution, seed=0):
        from PIL import ImageFile
        from torchvision import transforms as transforms
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        self.paths, self.resolution, self.seed = paths, resolution, seed
        norm = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                    (0.26862954, 0.26130258, 0.27577711))
        bicubic = transforms.InterpolationMode.BICUBIC
        self.center = transforms.Compose([
            transforms.Resize(resolution, interpolation=bicubic),
            transforms.CenterCrop(resolution), transforms.ToTensor(), norm])
        self.mild = transforms.Compose([
            transforms.RandomResizedCrop(resolution, scale=(0.70, 1.00),
                                         ratio=(0.85, 1.18), interpolation=bicubic),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(self.paths[index]) as source:
                image = source.convert("RGB")
        except Exception:
            return torch.zeros(len(VIEW_NAMES), 3, self.resolution, self.resolution), index, 0
        torch.manual_seed(self.seed * 1000003 + index)
        original = self.center(image)
        crops = [self.center(center_crop_ratio(image, ratio))
                 for ratio in (0.85, 0.70, 0.55, 0.40)]
        mild = [self.mild(image) for _ in range(5)]
        return torch.stack([original] + mild + crops, 0), index, 1


def encode_resolution(visual, base_position, paths, resolution, pool_path,
                      device="cpu", batch_size=1, view_batch_size=1, workers=0, seed=0):
    import torch
    from torch.utils.data import DataLoader
    visual.positional_embedding = torch.nn.Parameter(
        resize_positional_embedding(base_position, resolution // 32).to(device),
        requires_grad=False)
    visual.input_resolution = resolution
    dataset = ImageViews(paths, resolution, seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=(device != "cpu"))
    pool = np.lib.format.open_memmap(pool_path, mode="w+", dtype=np.float16,
                                    shape=(len(VIEW_NAMES), len(paths), FEATURE_DIM))
    failed = 0
    with torch.no_grad():
        for images, indices, ok in loader:
            flat = images.reshape(-1, 3, resolution, resolution)
            features = []
            for start in range(0, len(flat), view_batch_size):
                batch = flat[start:start + view_batch_size].to(device, non_blocking=True)
                features.append(visual(batch).float().cpu().numpy())
            values = np.concatenate(features, 0).reshape(len(images), len(VIEW_NAMES), FEATURE_DIM)
            pool[:, indices.numpy(), :] = values.transpose(1, 0, 2).astype(np.float16)
            failed += int((ok == 0).sum())
    pool.flush()
    return pool, failed


def write_submission(output_dir, paths, predictions, classes):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path, zip_path = output / "pred_results.csv", output / "pred_results.zip"
    if csv_path.exists() or zip_path.exists():
        raise FileExistsError("Output already contains pred_results.csv or pred_results.zip.")
    with csv_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("".join("%s,%s\n" % (Path(path).name, classes[int(pred)])
                             for path, pred in zip(paths, predictions)))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname="pred_results.csv")
    return csv_path, zip_path


class SavedPool:
    """Map the saved F.npy member on CPU; never modify the input archive."""
    def __init__(self, path, stack):
        path = Path(path)
        meta_path = path.with_name("pool_meta.json")
        with meta_path.open(encoding="utf-8") as stream:
            meta = json.load(stream)
        self.names, self.resolution = meta["view_names"], meta["res"]
        with np.load(path, allow_pickle=False) as archive:
            self.W = archive["W"].astype(np.float32)
            self.s = float(archive["s"])
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="s12_pool_")))
        destination = directory / "features.npy"
        with zipfile.ZipFile(path) as archive, archive.open("F.npy") as source:
            with destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        self.features = np.load(destination, mmap_mode="r", allow_pickle=False)
        stack.callback(self.features._mmap.close)
        if (self.features.ndim != 3 or self.features.shape[0] != len(self.names)
                or self.features.shape[2] != FEATURE_DIM or self.features.dtype != np.float16):
            raise ValueError("Saved pool F must be float16 with shape (views, images, 512).")
        self.seed = meta.get("seed", 0)
        if meta.get("cosine", True) is not True or meta.get("subcenters", 0) != 0:
            raise ValueError("Pool metadata does not describe the S12 cosine head.")


def verify_saved_pools(pool_448, pool_544, reference_logits=None, batch_size=256, max_images=0):
    """CPU-only mathematical verification; no image decoding or visual forward."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    with ExitStack() as stack:
        low, high = SavedPool(pool_448, stack), SavedPool(pool_544, stack)
        if (low.resolution, high.resolution) != RESOLUTIONS:
            raise ValueError("Provide the 448 and 544 pools in the stated order.")
        if low.seed != high.seed or low.features.shape[1] != high.features.shape[1]:
            raise ValueError("Both pools must use the same image order, count, and seed.")
        if not np.array_equal(low.W, high.W) or low.s != high.s:
            raise ValueError("Both pools must use the same classifier head.")
        n = low.features.shape[1]
        reference = None
        if reference_logits:
            reference = np.load(reference_logits, mmap_mode="r", allow_pickle=False)
            stack.callback(reference._mmap.close)
            if reference.shape != (n, NUM_CLASSES):
                raise ValueError("Reference logits shape does not match the saved pools.")
        if max_images < 0:
            raise ValueError("max_images must be nonnegative.")
        if max_images:
            n = min(n, max_images)
        max_abs, disagreements, close = 0.0, 0, True
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            logits = fuse_pools(low.features[:, start:stop], high.features[:, start:stop],
                                high.W, high.s, low.names, high.names)
            if not np.isfinite(logits).all():
                raise ValueError("Saved pools produced non-finite logits.")
            if reference is not None:
                expected = reference[start:stop]
                max_abs = max(max_abs, float(np.max(np.abs(logits - expected))))
                disagreements += int(np.count_nonzero(logits.argmax(1) != expected.argmax(1)))
                close = close and bool(np.allclose(logits, expected, rtol=1e-5, atol=2e-5))
        return {"images": n, "reference_compared": reference is not None,
                "max_abs_logit_error": max_abs if reference is not None else None,
                "argmax_disagreements": disagreements if reference is not None else None,
                "passed": close and disagreements == 0}


def predict(test_root, checkpoint, output_dir, device="cpu", batch_size=1,
            view_batch_size=1, workers=0, seed=0, fusion_batch_size=256):
    if min(batch_size, view_batch_size, fusion_batch_size) < 1 or workers < 0:
        raise ValueError("Batch sizes must be positive and workers must be nonnegative.")
    paths = list_images(test_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("pred_results.csv", "pred_results.zip")):
        raise FileExistsError("Use an output directory without existing submission files.")
    visual, base_position, W, s, classes = load_model(checkpoint, device)
    with tempfile.TemporaryDirectory(prefix="s12_features_", dir=output) as temporary:
        pools, failures = [], []
        try:
            for resolution in RESOLUTIONS:
                pool, failed = encode_resolution(
                    visual, base_position, paths, resolution,
                    Path(temporary) / ("features_%d.npy" % resolution), device,
                    batch_size, view_batch_size, workers, seed)
                pools.append(pool)
                failures.append(failed)
            predictions = np.empty(len(paths), dtype=np.int64)
            for start in range(0, len(paths), fusion_batch_size):
                stop = min(len(paths), start + fusion_batch_size)
                logits = fuse_pools(pools[0][:, start:stop], pools[1][:, start:stop], W, s)
                predictions[start:stop] = logits.argmax(1)
            csv_path, zip_path = write_submission(output, paths, predictions, classes)
        finally:
            for pool in pools:
                pool._mmap.close()
    return {"images": len(paths), "failed_images_per_resolution": failures,
            "csv": str(csv_path), "zip": str(zip_path)}
