"""Single-image backbone latency benchmark for Raspberry Pi 5.

Times the raw backbone forward pass — the LP head fit is microseconds and
not the bottleneck. Matches Phase 1 Step A exactly: pretrained backbone,
use_projection_head=false, 224x224 input.

Usage (on the Pi, inside the bamboo-env venv, from project root):

    python scripts/bench_rpi.py --backbone dino_vits16    --image ~/test.jpg
    python scripts/bench_rpi.py --backbone efficientnet_b0 --image ~/test.jpg

Optional:
    --warmup 5  --iters 30  --threads 4  --image-size 224
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.backbone import build_backbone


# RPi deployment budget (PHASE1_SERVER_GUIDE.md §6)
BUDGET_HARD_S = 5.0   # must be under this to ship at all
BUDGET_IDEAL_S = 2.0  # ideal target, INT8 if needed


def make_input(image_path: str | None, image_size: int) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    if image_path:
        img = Image.open(image_path).convert("RGB")
    else:
        # Fallback: synthetic image — fine for latency, real image preferred.
        img = Image.new("RGB", (image_size, image_size), (127, 127, 127))
    return tfm(img).unsqueeze(0)  # (1, 3, H, W)


def fmt(name: str, vals_s: list[float]) -> str:
    mean = statistics.mean(vals_s)
    std = statistics.stdev(vals_s) if len(vals_s) > 1 else 0.0
    median = statistics.median(vals_s)
    p95 = sorted(vals_s)[int(0.95 * len(vals_s)) - 1]
    return (
        f"  {name:<10}  median={median*1000:7.1f} ms   "
        f"p95={p95*1000:7.1f} ms   mean={mean*1000:7.1f}+/-{std*1000:.1f} ms"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True,
                    choices=["dino_vits16", "efficientnet_b0",
                             "resnet50", "mobilenet_v3_large", "dinov2_vits14"])
    ap.add_argument("--image", default=None, help="Path to a test image.")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch.set_num_threads (default: leave at torch default)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    print(f"== bench_rpi: {args.backbone} ==")
    print(f"   torch={torch.__version__}  threads={torch.get_num_threads()}  "
          f"image_size={args.image_size}")

    print("Loading backbone (first run downloads weights)...")
    t0 = time.perf_counter()
    model, feat_dim = build_backbone(args.backbone, pretrained=True)
    model.eval()
    load_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   loaded in {load_s:.1f}s   feat_dim={feat_dim}   params={n_params/1e6:.1f}M")

    x = make_input(args.image, args.image_size)
    print(f"   input shape={tuple(x.shape)}  using {'real image' if args.image else 'synthetic'}")

    # Warmup — first forwards include lazy allocation / kernel selection.
    print(f"Warmup x{args.warmup}...")
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = model(x)

    # Timed iterations.
    print(f"Timing x{args.iters}...")
    times: list[float] = []
    with torch.no_grad():
        for _ in range(args.iters):
            t = time.perf_counter()
            _ = model(x)
            times.append(time.perf_counter() - t)

    print()
    print(fmt("forward", times))

    median = statistics.median(times)
    print()
    if median <= BUDGET_IDEAL_S:
        verdict = f"PASS (ideal)  - under {BUDGET_IDEAL_S:.1f}s target"
    elif median <= BUDGET_HARD_S:
        verdict = f"PASS (acceptable) - under {BUDGET_HARD_S:.1f}s hard limit"
    else:
        verdict = f"FAIL - over {BUDGET_HARD_S:.1f}s hard limit; fall back to a smaller backbone"
    print(f"   Verdict: {verdict}")


if __name__ == "__main__":
    main()
