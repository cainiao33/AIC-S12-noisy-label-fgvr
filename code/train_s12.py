"""Command-line entry for the fixed S12 training recipe."""

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def product_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def image_root(value):
    if value:
        return Path(value).expanduser().resolve()
    value = os.environ.get("AIC_DATA_ROOT")
    if value:
        root = Path(value).expanduser().resolve()
        return root / "train" if (root / "train").is_dir() else root
    return None


def check_dependencies():
    vendor = Path(__file__).resolve().parent / "third_party" / "CLIP"
    sys.path.insert(0, str(vendor))
    modules = (
        ("numpy", "numpy"), ("torch", "torch"), ("torchvision", "torchvision"),
        ("PIL", "Pillow"), ("sklearn", "scikit-learn"), ("tqdm", "tqdm"),
        ("ftfy", "ftfy"), ("regex", "regex"),
    )
    results = {}
    okay = True
    for module, distribution in modules:
        try:
            importlib.import_module(module)
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = "available"
            results[distribution] = version
        except Exception as exc:
            results[distribution] = type(exc).__name__ + ": " + str(exc)
            okay = False
    try:
        if not (vendor / "clip" / "__init__.py").is_file():
            raise ImportError("Missing bundled CLIP implementation")
        module = importlib.import_module("clip")
        if not Path(module.__file__).resolve().is_relative_to(vendor.resolve()):
            raise ImportError("CLIP must be imported from the bundled implementation")
        results["CLIP"] = "bundled implementation available"
    except Exception as exc:
        results["CLIP"] = type(exc).__name__ + ": " + str(exc)
        okay = False
    print(json.dumps({"dependencies_ok": okay, "dependencies": results}, indent=2))
    return okay


def parser():
    result = argparse.ArgumentParser(
        description="Train S12: fixed CLIP ViT-B/32 recipe, 448 pixels, 30 epochs, 500 classes.",
        epilog="Product paths are relative to the product root. --train-root points directly to class directories. "
               "AIC_DATA_ROOT may point to that directory or its parent containing train/.",
    )
    result.add_argument("--train-root", help="User training image root containing 0000/ through 0499/")
    result.add_argument("--data-dir", default="data", help="Training cache directory (default: data)")
    result.add_argument("--clip-weights", default="weights/clip_pretrained.pt", help="Local CLIP pretrained checkpoint")
    result.add_argument("--output-dir", default="runs/s12", help="Empty directory for new checkpoints (default: runs/s12)")
    result.add_argument("--num-workers", type=int, default=6, help="Training data workers (default: 6)")
    result.add_argument("--eval-workers", type=int, default=6, help="Validation data workers (default: 6)")
    result.add_argument("--loader-timeout", type=int, default=600, help="DataLoader timeout in seconds (default: 600)")
    result.add_argument("--check-deps", action="store_true", help="Import dependencies without loading weights or training")
    result.add_argument("--check-data", action="store_true", help="Validate caches; also check image presence when a root is provided")
    result.add_argument("--show-config", action="store_true", help="Print the fixed S12 recipe without training")
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.num_workers < 0 or args.eval_workers < 0 or args.loader_timeout < 0:
        cli.error("Worker counts and timeout must be nonnegative")
    inspection = args.check_deps or args.check_data or args.show_config
    dependencies_ok = check_dependencies() if args.check_deps else True
    if not dependencies_ok:
        return 1
    options = SimpleNamespace(
        train_root=image_root(args.train_root), data_dir=product_path(args.data_dir),
        clip_weights=product_path(args.clip_weights), output_dir=product_path(args.output_dir),
        num_workers=args.num_workers, eval_workers=args.eval_workers, loader_timeout=args.loader_timeout,
    )
    if args.check_data or args.show_config or not inspection:
        try:
            from s12_training import S12_RECIPE, build_training_indices, load_training_cache, train
            if args.show_config:
                print(json.dumps(S12_RECIPE, indent=2))
            if args.check_data:
                paths, labels, classes, W, b = load_training_cache(
                    options.data_dir, options.train_root, check_images=options.train_root is not None,
                )
                training, validation, small, prior = build_training_indices(labels)
                print(json.dumps({
                    "training_cache_ok": True, "training_images": len(labels), "classes": len(classes),
                    "head_W_shape": list(W.shape), "head_b_shape": list(b.shape),
                    "training_rows_with_oversampling": len(training), "selection_subset_rows": len(validation),
                    "selection_subset_in_training": True, "small_classes": int(small.sum()),
                    "image_presence_checked": options.train_root is not None,
                }, indent=2))
            if not inspection:
                if options.train_root is None:
                    cli.error("Provide --train-root or AIC_DATA_ROOT")
                train(options)
        except (ImportError, OSError, ValueError, KeyError) as exc:
            print("S12: " + str(exc), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
