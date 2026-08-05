"""Synthetic scalability benchmark for the BamboID inference pipeline.

Two benchmarks, each using random unit-sphere tensors of dimension d=384
(matching the DINO ViT-S+/16 CLS-token output) with no backbone forward pass.

  1. INFERENCE SESSION — validates that a session of up to 50 query images
     queried against a 100-species × 300-image gallery stays within budget.
     Mirrors the deployed identify_from_embeddings() flow:
       a. Accumulate Q embeddings one at a time.
       b. After each addition: mean → L2 renorm → single LP forward pass.
     The LP head is pre-trained and cached (never retrained between queries
     within a session). Query count Q is swept over {1, 5, 10, 20, 50}.

  2. LP TRAINING (REGISTRATION) — validates that fitting a fresh LP head on
     100 species × 300 images/species (N=30,000 stored embeddings, 100 Adam
     steps) completes in a reasonable time.  This fires ONCE per registration
     event, not per query.  The sweep covers
       C ∈ {13, 25, 50, 100} species  ×  k ∈ {10, 50, 100, 300} images/species.

Usage (from bamboo-fsl project root):
    python scripts/bench_inference_scalability.py
    python scripts/bench_inference_scalability.py --device cpu --iters 100
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Constants ─────────────────────────────────────────────────────────────────
FEAT_DIM = 384          # DINO ViT-S+/16 CLS-token output dimension

LP_STEPS      = 100     # Adam gradient steps (matches deployed _LP_STEPS)
LP_LR         = 0.01
LP_WD         = 1e-3

TARGET_C      = 100     # target species count
TARGET_K      = 300     # target images per species
TARGET_N      = TARGET_C * TARGET_K   # = 30 000

# Inference-session sweep: number of accumulated query images Q
QUERY_SWEEP   = [1, 5, 10, 20, 50]

# Registration sweep: (C, k) pairs → N = C × k
REGISTRATION_SWEEP_C = [13, 25, 50, 100]
REGISTRATION_SWEEP_K = [10, 50, 100, 300]

WARMUP = 10
ITERS  = 50


# ── Helpers ───────────────────────────────────────────────────────────────────
def _rand_emb(*shape, device) -> torch.Tensor:
    t = torch.randn(*shape, device=device)
    return F.normalize(t, dim=-1)


def _time_fn(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return times


def _stats(times_s: list[float]) -> dict:
    t_ms = [x * 1000 for x in times_s]
    return {
        "median_ms": round(statistics.median(t_ms), 4),
        "mean_ms":   round(statistics.mean(t_ms),   4),
        "std_ms":    round(statistics.stdev(t_ms),  4),
        "p95_ms":    round(sorted(t_ms)[int(0.95 * len(t_ms)) - 1], 4),
    }


# ── Benchmark 1: Inference session ───────────────────────────────────────────
def bench_inference_session(query_sweep: list[int], C: int,
                             device: torch.device,
                             warmup: int, iters: int) -> list[dict]:
    """
    Per-query cost as Q (number of accumulated images in the session) grows.

    Each step mirrors identify_from_embeddings():
      1. Stack Q embeddings  →  mean  →  L2 renorm  →  (1, d) query vector.
      2. Single LP forward pass:  (1, d) × (d, C)  →  (1, C) logits.

    The LP head is fixed (pre-trained, cached); no retraining happens here.
    """
    head = nn.Linear(FEAT_DIM, C, bias=True).to(device)
    head.eval()
    torch.manual_seed(42)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)

    results = []
    for Q in query_sweep:
        embs = _rand_emb(Q, FEAT_DIM, device=device)   # pre-draw Q embeddings

        def _step():
            mean = embs[:Q].mean(dim=0)                  # (d,)
            q    = F.normalize(mean.unsqueeze(0), dim=-1) # (1, d)
            with torch.no_grad():
                head(q)                                   # (1, C)

        times = _time_fn(_step, warmup, iters)
        r = {"Q": Q, "C": C, **_stats(times)}
        results.append(r)
        print(f"  session  Q={Q:>3} queries  C={C} species"
              f"   median={r['median_ms']:.4f} ms   p95={r['p95_ms']:.4f} ms")

    return results


# ── Benchmark 2: LP training (registration) ───────────────────────────────────
def bench_lp_training(c_sweep: list[int], k_sweep: list[int],
                       device: torch.device,
                       warmup: int, iters: int) -> list[dict]:
    """
    LP fitting cost: 100 Adam steps on N = C × k stored embeddings.

    This is the registration-time cost — fires once when the gallery changes,
    NOT at query time.  The head is trained from scratch each iteration to
    avoid JIT warm-up artefacts biasing the timing.
    """
    results = []
    for C in c_sweep:
        for k in k_sweep:
            N = C * k
            sup_emb   = _rand_emb(N, FEAT_DIM, device=device)
            sup_label = torch.randint(0, C, (N,), device=device)

            def _train():
                torch.manual_seed(0)
                head = nn.Linear(FEAT_DIM, C, bias=True).to(device)
                nn.init.xavier_uniform_(head.weight)
                nn.init.zeros_(head.bias)
                opt = torch.optim.Adam(
                    head.parameters(), lr=LP_LR, weight_decay=LP_WD,
                )
                head.train()
                for _ in range(LP_STEPS):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(head(sup_emb), sup_label).backward()
                    opt.step()

            times = _time_fn(_train, warmup, iters)
            r = {"C": C, "k": k, "N": N, **_stats(times)}
            results.append(r)
            print(f"  train  C={C:>4} species  k={k:>4} img/sp"
                  f"  N={N:>7}   median={r['median_ms']:.1f} ms"
                  f"   p95={r['p95_ms']:.1f} ms")

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────
def _make_figure(session_results: list[dict], training_results: list[dict],
                 out_path: Path, device_label: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"BamboID Inference Scalability — DINO ViT-S+/16 LP  (d=384, {device_label})\n"
        "Random synthetic embeddings; backbone forward pass excluded (constant ~158 ms on RPi CM5)",
        fontsize=11, fontweight="bold",
    )

    # ── Left: per-query session cost vs Q ────────────────────────────────────
    Q_vals  = [r["Q"]         for r in session_results]
    med_s   = [r["median_ms"] for r in session_results]
    p95_s   = [r["p95_ms"]    for r in session_results]
    C_label = session_results[0]["C"]

    ax1.plot(Q_vals, med_s, "o-",  color="#e05c4b", lw=2, label="median")
    ax1.plot(Q_vals, p95_s, "s--", color="#e05c4b", lw=1.5, alpha=0.6, label="p95")
    ax1.axvline(50, ls="--", color="#4a90d9", lw=1.2, alpha=0.8, label="target (Q=50)")
    ax1.set_xlabel("Accumulated query images per session  Q")
    ax1.set_ylabel("Per-query latency (ms)\n(mean + L2 renorm + LP forward)")
    ax1.set_title(f"Inference Session  (C={C_label} species, k=300 img/sp)\nLP head cached — not retrained between queries")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    v_q50 = next(r["median_ms"] for r in session_results if r["Q"] == 50)
    ax1.annotate(
        f"Q=50 → {v_q50:.4f} ms",
        xy=(50, v_q50), xytext=(35, v_q50 + max(med_s) * 0.3),
        fontsize=8.5, color="#4a90d9",
        arrowprops=dict(arrowstyle="->", color="#4a90d9", lw=1.2),
    )

    # ── Right: LP training time heatmap (C × k) ──────────────────────────────
    c_vals = sorted(set(r["C"] for r in training_results))
    k_vals = sorted(set(r["k"] for r in training_results))
    med_mat = np.array([
        [next(r["median_ms"] for r in training_results if r["C"] == c and r["k"] == k)
         for k in k_vals]
        for c in c_vals
    ])

    im = ax2.imshow(med_mat, aspect="auto", cmap="YlOrRd")
    ax2.set_xticks(range(len(k_vals)))
    ax2.set_xticklabels([str(k) for k in k_vals])
    ax2.set_yticks(range(len(c_vals)))
    ax2.set_yticklabels([str(c) for c in c_vals])
    ax2.set_xlabel("Registered images per species  k")
    ax2.set_ylabel("Registered species  C")
    ax2.set_title(f"LP Training Time at Registration\n({LP_STEPS} Adam steps on C×k stored embeddings)")

    for i, c in enumerate(c_vals):
        for j, k in enumerate(k_vals):
            v = med_mat[i, j]
            ax2.text(j, i, f"{v:.0f}ms", ha="center", va="center",
                     fontsize=9, color="black" if v < med_mat.max() * 0.6 else "white",
                     fontweight="bold" if (c == TARGET_C and k == TARGET_K) else "normal")

    # Highlight target cell
    t_i = c_vals.index(TARGET_C) if TARGET_C in c_vals else None
    t_j = k_vals.index(TARGET_K) if TARGET_K in k_vals else None
    if t_i is not None and t_j is not None:
        from matplotlib.patches import Rectangle
        ax2.add_patch(Rectangle(
            (t_j - 0.5, t_i - 0.5), 1, 1,
            fill=False, edgecolor="#4a90d9", lw=2.5, label=f"target ({TARGET_C}×{TARGET_K})",
        ))
        ax2.legend(fontsize=9, loc="upper left")

    plt.colorbar(im, ax=ax2, label="Median latency (ms)")

    fig.text(
        0.5, 0.01,
        "LP training fires once per registration event (not per query). "
        "Inference-session cost excludes the constant ~158 ms backbone — "
        "post-backbone overhead is negligible vs. the real-time budget.",
        ha="center", fontsize=8, color="#555555",
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure -> {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",  default="cpu")
    ap.add_argument("--warmup",  type=int, default=WARMUP)
    ap.add_argument("--iters",   type=int, default=ITERS)
    ap.add_argument("--out",     default="results/inference_scalability")
    args = ap.parse_args()

    device    = torch.device(args.device)
    root      = Path(__file__).resolve().parent.parent
    out_dir   = root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_label = str(device).upper()

    print(f"== BamboID scalability benchmark  device={dev_label} "
          f"warmup={args.warmup} iters={args.iters} ==\n")

    print(f"[ Benchmark 1 — Inference session: Q sweep at C={TARGET_C}, k={TARGET_K} ]")
    session_results = bench_inference_session(
        QUERY_SWEEP, TARGET_C, device, args.warmup, args.iters)

    print(f"\n[ Benchmark 2 — LP training at registration: C×k sweep ]")
    training_results = bench_lp_training(
        REGISTRATION_SWEEP_C, REGISTRATION_SWEEP_K,
        device, args.warmup, args.iters)

    payload = {
        "device":           dev_label,
        "feat_dim":         FEAT_DIM,
        "lp_steps":         LP_STEPS,
        "warmup":           args.warmup,
        "iters":            args.iters,
        "target_C":         TARGET_C,
        "target_k":         TARGET_K,
        "inference_session": session_results,
        "lp_training":      training_results,
    }
    json_path = out_dir / "scalability_results.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results -> {json_path}")

    _make_figure(session_results, training_results, out_dir / "scalability.png", dev_label)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n-- Summary -----------------------------------------------------------")
    print(f"  Inference session (C={TARGET_C} species, k={TARGET_K} img/sp):")
    for r in session_results:
        print(f"    Q={r['Q']:>2} queries  → {r['median_ms']:.4f} ms median"
              f"   p95={r['p95_ms']:.4f} ms")

    target_train = next(
        (r for r in training_results if r["C"] == TARGET_C and r["k"] == TARGET_K), None)
    baseline_train = next(
        (r for r in training_results if r["C"] == 13 and r["k"] == 10), None)
    print(f"\n  LP training at registration:")
    if baseline_train:
        print(f"    baseline  (C=13,  k=10,   N=130)    → {baseline_train['median_ms']:.1f} ms median")
    if target_train:
        print(f"    target    (C=100, k=300, N=30000)   → {target_train['median_ms']:.1f} ms median")
    print()
    print("  Backbone forward (~158 ms, RPi CM5) dominates query time.")
    print("  LP training fires once per registration event, not per query.")


if __name__ == "__main__":
    main()
