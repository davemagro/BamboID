"""Backbone × classifier inference latency benchmark for Raspberry Pi 5.

Measures end-to-end per-query inference time for all 4 backbones × 3 classifier
variants, matching the canonical Experiment 1 setup (13-way 10-shot):

  Backbones:
    resnet50           ResNet-50,        CNN supervised,   feat_dim=2048
    efficientnet_b0    EfficientNet-B0,  CNN supervised,   feat_dim=1280
    mobilenet_v3_large MobileNet-V3-L,   CNN supervised,   feat_dim=960
    dinov3_vits16      DINOv3 ViT-S+/16, SSL,              feat_dim=384

  Classifiers (per-query cost, support already stored as embeddings):
    SS (centered)   backbone + center-subtract + cosine similarity
    SS (no center)  backbone + cosine similarity
    LinearProbe     backbone + LP head forward (head pre-trained at registration)

Classifier steps use synthetic unit-sphere support embeddings so no dataset
is required. The backbone forward dominates (>99% of total time); classifier
overhead is shown separately for completeness.

Usage (on RPi, from project root):
    python scripts/bench_backbone_classifiers_rpi.py
    python scripts/bench_backbone_classifiers_rpi.py --warmup 5 --iters 30
    python scripts/bench_backbone_classifiers_rpi.py --image ~/sample.jpg
    python scripts/bench_backbone_classifiers_rpi.py \\
        --out results/rpi_backbone_classifier_bench.json

Outputs: printed summary table + optional JSON file.

Note: DINOv3 requires the weights to be cached locally in ~/.cache/huggingface/
(copied from the training server via scp before running this script).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.backbone import build_backbone

# ── Experiment settings ────────────────────────────────────────────────────────
N_WAY  = 13
K_SHOT = 10

BUDGET_MS = 2000.0  # 2 s hard deployment budget

BACKBONES = [
    ("resnet50",           "ResNet-50",         2048),
    ("efficientnet_b0",    "EfficientNet-B0",   1280),
    ("mobilenet_v3_large", "MobileNet-V3-L",     960),
    ("dinov3_vits16",      "DINOv3 ViT-S+/16",  384),
]

CLASSIFIERS = [
    ("ss",       "SS (centered)"),
    ("ss_noctr", "SS (no center)"),
    ("lp",       "LinearProbe"),
]

# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_input(image_path: str | None, image_size: int) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    if image_path and Path(image_path).exists():
        img = Image.open(image_path).convert("RGB")
        src = "real"
    else:
        img = Image.new("RGB", (image_size, image_size), (127, 127, 127))
        src = "synthetic"
    return tfm(img).unsqueeze(0), src  # (1, C, H, W), str


def _rand_unit(shape: tuple, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(seed)
    v = torch.randn(*shape, generator=gen)
    return F.normalize(v, dim=-1)


def _build_support(feat_dim: int):
    """Synthetic support: n_way*k_shot unit-sphere embeddings → protos + center."""
    emb = _rand_unit((N_WAY * K_SHOT, feat_dim), seed=0)
    labels = torch.arange(N_WAY).repeat_interleave(K_SHOT)
    # Class prototypes: per-class mean, re-normalized
    protos = torch.stack([F.normalize(emb[labels == c].mean(0), dim=-1)
                          for c in range(N_WAY)])  # (n_way, feat_dim)
    center = emb.mean(0)  # (feat_dim,)
    return emb, labels, protos, center


def _fit_lp(emb: torch.Tensor, labels: torch.Tensor,
            feat_dim: int, n_steps: int = 100) -> nn.Linear:
    head = nn.Linear(feat_dim, N_WAY)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(head.parameters(), lr=0.01, weight_decay=1e-3)
    head.train()
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(emb), labels).backward()
        opt.step()
    head.eval()
    return head


def _stats(times_ms: list[float]) -> dict:
    s = sorted(times_ms)
    n = len(s)
    return {
        "mean_ms":   round(statistics.mean(s), 3),
        "median_ms": round(statistics.median(s), 3),
        "std_ms":    round(statistics.stdev(s) if n > 1 else 0.0, 3),
        "p95_ms":    round(s[max(0, int(0.95 * n) - 1)], 3),
        "min_ms":    round(s[0], 3),
        "max_ms":    round(s[-1], 3),
    }

# ── Per-backbone benchmark ─────────────────────────────────────────────────────

def bench_backbone(bb_name: str, bb_label: str, feat_dim: int,
                   x: torch.Tensor, warmup: int, iters: int) -> dict | None:
    print(f"\n--- {bb_label} ({bb_name}, dim={feat_dim}) ---")

    # Load
    t_load = time.perf_counter()
    try:
        model, _ = build_backbone(bb_name, pretrained=True)
    except Exception as exc:
        print(f"  [SKIP] load failed: {exc}")
        return None
    load_s = time.perf_counter() - t_load
    n_params = sum(p.numel() for p in model.parameters())
    model.eval()
    print(f"  Loaded {load_s:.1f}s  params={n_params/1e6:.1f}M")

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(x)

    # ── 1. Backbone forward ────────────────────────────────────────────────
    bb_times = []
    with torch.no_grad():
        for _ in range(iters):
            t = time.perf_counter()
            emb_raw = model(x)          # (1, feat_dim)
            bb_times.append((time.perf_counter() - t) * 1000)

    bb_st = _stats(bb_times)
    print(f"  Backbone  median={bb_st['median_ms']:7.1f} ms  "
          f"p95={bb_st['p95_ms']:7.1f} ms")

    # Pre-compute one embedding for classifier timing (avoids re-running backbone)
    with torch.no_grad():
        emb_q = F.normalize(model(x), dim=-1).squeeze(0)  # (feat_dim,)

    # Build synthetic support structures (done once at registration time in app)
    supp_emb, supp_labels, protos, center = _build_support(feat_dim)

    print("  Fitting LP head on synthetic support...")
    t_lp = time.perf_counter()
    lp_head = _fit_lp(supp_emb, supp_labels, feat_dim)
    lp_fit_ms = (time.perf_counter() - t_lp) * 1000
    print(f"  LP fit: {lp_fit_ms:.1f} ms (registration-time cost, not query-time)")

    # ── 2. Classifier predict (query-time only; backbone already done) ────
    clf_results = {}
    for clf_key, clf_label in CLASSIFIERS:
        times = []
        for _ in range(iters):
            t = time.perf_counter()

            if clf_key == "ss":
                # center-subtract, renorm, cosine sim
                q = F.normalize(emb_q - center, dim=-1).unsqueeze(0)   # (1, d)
                _ = (q @ protos.T).argmax(dim=-1)

            elif clf_key == "ss_noctr":
                # cosine sim (emb_q already L2-normalized)
                q = emb_q.unsqueeze(0)                                  # (1, d)
                _ = (q @ protos.T).argmax(dim=-1)

            elif clf_key == "lp":
                with torch.no_grad():
                    _ = lp_head(emb_q.unsqueeze(0)).argmax(dim=-1)

            times.append((time.perf_counter() - t) * 1000)

        clf_st = _stats(times)
        clf_results[clf_key] = clf_st

        # Total = backbone + classifier
        total_ms = bb_st["median_ms"] + clf_st["median_ms"]
        verdict = "PASS" if total_ms < BUDGET_MS else "FAIL"
        print(f"  {clf_label:<22}  clf={clf_st['median_ms']:.3f} ms  "
              f"total={total_ms:.1f} ms  [{verdict}]")

    return {
        "backbone_key":    bb_name,
        "backbone_label":  bb_label,
        "feat_dim":        feat_dim,
        "n_params":        n_params,
        "load_s":          round(load_s, 2),
        "backbone":        bb_st,
        "lp_fit_ms":       round(lp_fit_ms, 1),
        "classifiers":     clf_results,
    }

# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Backbone × classifier inference latency benchmark (RPi 5)")
    ap.add_argument("--image",      default=None,
                    help="Path to a real test image (optional; uses synthetic if absent)")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--warmup",     type=int, default=5,
                    help="Warmup forward passes before timing (default: 5)")
    ap.add_argument("--iters",      type=int, default=30,
                    help="Timed iterations per backbone (default: 30)")
    ap.add_argument("--threads",    type=int, default=None,
                    help="torch.set_num_threads (default: torch auto-detect)")
    ap.add_argument("--out",        default=None,
                    help="Save results to this JSON file")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    print("=" * 65)
    print("  BamboID - Backbone x Classifier Inference Latency (RPi 5)")
    print("=" * 65)
    print(f"  torch={torch.__version__}  threads={torch.get_num_threads()}")
    print(f"  Setting: {N_WAY}-way {K_SHOT}-shot  "
          f"warmup={args.warmup}  iters={args.iters}")

    x, img_src = _make_input(args.image, args.image_size)
    print(f"  Input: {img_src} ({args.image_size}px)  "
          f"Budget: {BUDGET_MS:.0f} ms")
    print()

    all_results = {}
    for bb_name, bb_label, feat_dim in BACKBONES:
        r = bench_backbone(bb_name, bb_label, feat_dim, x, args.warmup, args.iters)
        if r is not None:
            all_results[bb_name] = r

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n")
    print("=" * 65)
    print("  SUMMARY - median total latency (backbone + classifier), ms")
    print("=" * 65)
    hdr = f"  {'Backbone':<20}  {'SS+ctr':>9}  {'SS-noctr':>9}  {'LP':>9}  {'Params':>8}"
    print(hdr)
    print("  " + "-" * 63)
    for bb_name, bb_label, _ in BACKBONES:
        if bb_name not in all_results:
            print(f"  {bb_label:<20}  [SKIPPED]")
            continue
        r = all_results[bb_name]
        bb_med = r["backbone"]["median_ms"]
        clfs   = r["classifiers"]
        cells  = []
        for clf_key, _ in CLASSIFIERS:
            if clf_key in clfs:
                total = bb_med + clfs[clf_key]["median_ms"]
                cells.append(f"{total:9.1f}")
            else:
                cells.append(f"{'—':>9}")
        n_m = r["n_params"] / 1e6
        print(f"  {bb_label:<20}  {'  '.join(cells)}  {n_m:7.1f}M")
    print()

    # ── Save JSON ──────────────────────────────────────────────────────────────
    payload = {
        "config": {
            "n_way":      N_WAY,
            "k_shot":     K_SHOT,
            "warmup":     args.warmup,
            "iters":      args.iters,
            "image_size": args.image_size,
            "image_src":  img_src,
            "threads":    torch.get_num_threads(),
            "torch":      torch.__version__,
            "budget_ms":  BUDGET_MS,
        },
        "results": all_results,
    }

    out_path = Path(args.out) if args.out else \
        Path(__file__).parent.parent / "results" / "rpi_backbone_classifier_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Results saved -> {out_path}")


if __name__ == "__main__":
    main()
