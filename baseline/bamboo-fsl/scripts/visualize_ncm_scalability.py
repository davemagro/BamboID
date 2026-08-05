"""
Plot NCM OOD recall vs n_known with shaded std deviation band.

Usage (from bamboo-fsl project root):
    python scripts/visualize_ncm_scalability.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS = (
    Path(__file__).resolve().parent.parent
    / "results" / "eval_ood_threshold_dinov3_vits" / "threshold_results.json"
)
OUT_PATH = RESULTS.parent / "ncm_scalability.png"


def main() -> None:
    with open(RESULTS) as f:
        data = json.load(f)

    pts = sorted(data["n_known_sweep"]["ncm"], key=lambda p: p["n_known"])
    nk   = np.array([p["n_known"]               for p in pts])
    mean = np.array([p["ood_recall"]["mean"]     for p in pts])
    std  = np.array([p["ood_recall"]["std"]      for p in pts])

    # annotate where n_holdout becomes small
    n_total = 13
    n_holdout = n_total - nk   # OOD species available for evaluation

    fig, ax = plt.subplots(figsize=(8, 5))

    # shaded std band
    ax.fill_between(nk, mean - std, mean + std,
                    color="#9b59b6", alpha=0.18, label="±1 std dev")

    # main line
    ax.plot(nk, mean, color="#9b59b6", marker="o", lw=2.5,
            markersize=7, zorder=4, label="NCM OOD recall")

    # annotate each point with mean ± std
    for x, m, s, nh in zip(nk, mean, std, n_holdout):
        ax.annotate(
            f"{m:.2f}\n(±{s:.2f})",
            xy=(x, m), xytext=(0, 14), textcoords="offset points",
            ha="center", fontsize=8, color="#4a235a",
        )
        # small label for n_holdout
        ax.annotate(
            f"n_ood={nh}",
            xy=(x, m - s - 0.04), ha="center", fontsize=7, color="#888",
        )

    # reference lines
    ax.axhline(0.90, ls="--", color="gray", lw=1, alpha=0.5, label="90% reference")
    ax.axhline(0.70, ls=":",  color="gray", lw=1, alpha=0.35)

    # shade unreliable region (n_holdout <= 2)
    ax.axvspan(10.5, nk.max() + 0.5, color="#f5a623", alpha=0.08,
               label="Low OOD sample region (n_ood ≤ 2)")

    ax.set_xlabel("Registered species (n_known)", fontsize=11)
    ax.set_ylabel("OOD recall @ 5% FRR", fontsize=11)
    ax.set_title(
        "NCM Rejection Recall vs Catalog Size\n"
        "DINOv3 ViT-S+/16 LP · aggregated queries (n_query=10) · 5-fold",
        fontsize=11, fontweight="bold",
    )
    ax.set_xticks(nk)
    ax.set_ylim(0.0, 1.25)
    ax.set_xlim(nk.min() - 0.5, nk.max() + 0.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")

    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
