"""Run S12 image inference or verify fusion using saved feature pools on CPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parser():
    ap = argparse.ArgumentParser(description="S12: CLIP ViT-B/32 multi-view cosine inference.")
    ap.add_argument("--test-root", type=Path, help="Flat directory of test images, sorted by filename.")
    ap.add_argument("--checkpoint", type=Path,
                    default=Path(__file__).resolve().parent.parent / "weights" / "s12_final.pt",
                    help="S12 checkpoint (default: ../weights/s12_final.pt relative to this script).")
    ap.add_argument("--output-dir", type=Path, help="Directory for pred_results.csv and pred_results.zip.")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch-size", type=int, default=1, help="Images decoded together (default: 1).")
    ap.add_argument("--view-batch-size", type=int, default=1,
                    help="Maximum views per visual forward; 1 minimizes memory.")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="Per-image augmentation seed (default: 0).")
    ap.add_argument("--fusion-batch-size", type=int, default=256)
    ap.add_argument("--pool-448", type=Path, help="Saved 448 pool.npz; requires sibling pool_meta.json.")
    ap.add_argument("--pool-544", type=Path, help="Saved 544 pool.npz; requires sibling pool_meta.json.")
    ap.add_argument("--reference-logits", type=Path,
                    help="Optional saved logits.npy for CPU fusion comparison.")
    ap.add_argument("--verify-limit", type=int, default=0,
                    help="Verify only the first N pool rows; 0 verifies all rows.")
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    if args.device == "cpu":
        # Avoid loading a second OpenMP runtime in CPU NumPy/Torch environments.
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    from s12_inference import predict, verify_saved_pools
    if args.pool_448 is not None or args.pool_544 is not None:
        if args.pool_448 is None or args.pool_544 is None:
            ap.error("--pool-448 and --pool-544 must be provided together.")
        if args.test_root is not None or args.output_dir is not None:
            ap.error("Saved-pool verification requires only the pool and reference arguments.")
        if args.verify_limit < 0:
            ap.error("--verify-limit must be nonnegative.")
        result = verify_saved_pools(args.pool_448, args.pool_544,
                                    args.reference_logits, args.fusion_batch_size,
                                    max_images=args.verify_limit)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.reference_logits is not None or args.verify_limit:
        ap.error("--reference-logits and --verify-limit require saved feature pools.")
    if args.test_root is None or args.output_dir is None:
        ap.error("Image inference requires --test-root and --output-dir.")
    result = predict(args.test_root, args.checkpoint, args.output_dir, args.device,
                     args.batch_size, args.view_batch_size, args.num_workers,
                     args.seed, args.fusion_batch_size)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
