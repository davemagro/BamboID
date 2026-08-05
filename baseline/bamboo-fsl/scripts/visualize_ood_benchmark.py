"""
Visualize OOD benchmark results from eval_ood_dinov3_vits.

Three panels:
  1. AUROC + FPR95 grouped bar chart (all 7 methods)
  2. Per-species difficulty (mean AUROC when held out, across all methods)
  3. Per-method per-species AUROC heatmap

Usage (from bamboo-fsl project root):
    python scripts/visualize_ood_benchmark.py
    python scripts/visualize_ood_benchmark.py --results results/eval_ood_dinov3_vits/ood_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS = (
    Path(__file__).resolve().parent.parent
    / "results" / "eval_ood_dinov3_vits" / "ood_results.json"
)
OUT_PATH = DEFAULT_RESULTS.parent / "ood_benchmark.png"

METHOD_LABELS = {
    "msp":          "MSP",
    "energy":       "Energy",
    "entropy":      "Entropy",
    "mahalanobis":  "Mahalanobis",
    "knn":          "kNN",
    "ncm":          "NCM",
    "rmd":          "RMD",
}
METHOD_COLORS = {
    "msp":          "#e05c4b",
    "energy":       "#f5a623",
    "entropy":      "#f5d623",
    "mahalanobis":  "#7ac47a",
    "knn":          "#4a90d9",
    "ncm":          "#9b59b6",
    "rmd":          "#2ecc71",
}
SPECIES_LABELS = {
    "bagacay": "Bagacay",
    "bangto": "Bangto",
    "bayug": "Bayug",
    "bolo": "Bolo",
    "botong": "Botong",
    "budha": "Budha",
    "chinese-bamboo": "Chinese bamboo",
    "golden-bamboo": "Golden bamboo",
    "green-tiring": "Green tiring",
    "tinik": "Tinik",
    "unknown-species-1": "Unknown sp. 1",
    "unknown-species-3": "Unknown sp. 3",
    "yellow-tiring": "Yellow tiring",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    summary = data["summary"]
    ranking = [m for m, _ in summary["ranking_by_auroc"]]
    methods = [m for m in ranking if m in METHOD_LABELS]

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(
        "FSOSR OOD Detection Benchmark — DINOv3 ViT-S+/16 LP\n"
        f"Leave-out-species protocol · {data['config']['n_folds_run']} folds · "
        f"n_holdout={data['config']['n_holdout']}",
        fontsize=13, fontweight="bold", y=0.98,
    )

    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)
    ax_bar  = fig.add_subplot(gs[0, :])   # full top row
    ax_sp   = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])

    # ── Panel 1: AUROC + FPR95 grouped bar chart ─────────────────────────────
    x = np.arange(len(methods))
    w = 0.35
    auroc_means = [summary[m]["auroc"]["mean"] for m in methods]
    auroc_stds  = [summary[m]["auroc"]["std"]  for m in methods]
    fpr_means   = [summary[m]["fpr95"]["mean"] for m in methods]
    fpr_stds    = [summary[m]["fpr95"]["std"]  for m in methods]

    bars_a = ax_bar.bar(x - w/2, auroc_means, w, yerr=auroc_stds,
                        color=[METHOD_COLORS[m] for m in methods],
                        capsize=4, label="AUROC (higher is better)", zorder=3)
    bars_f = ax_bar.bar(x + w/2, fpr_means, w, yerr=fpr_stds,
                        color=[METHOD_COLORS[m] for m in methods],
                        capsize=4, alpha=0.45, label="FPR@95 (lower is better)", zorder=3)

    # Value labels on bars
    for bar, val, std in zip(bars_a, auroc_means, auroc_stds):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, val in zip(bars_f, fpr_means):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, color="#444")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([METHOD_LABELS[m] for m in methods], fontsize=11)
    ax_bar.set_ylim(0, 1.12)
    ax_bar.axhline(0.9, ls="--", color="gray", lw=1, alpha=0.5, zorder=1)
    ax_bar.axhline(0.5, ls=":",  color="gray", lw=1, alpha=0.3, zorder=1)
    ax_bar.set_ylabel("Score", fontsize=11)
    ax_bar.set_title("Method Comparison: AUROC vs FPR@95 (mean ± std across folds)", fontsize=11)
    ax_bar.grid(axis="y", alpha=0.3, zorder=0)
    ax_bar.legend(fontsize=9, loc="upper right")

    # Highlight RMD as winner
    winner_idx = methods.index("rmd") if "rmd" in methods else 0
    ax_bar.get_xticklabels()[winner_idx].set_color(METHOD_COLORS["rmd"])
    ax_bar.get_xticklabels()[winner_idx].set_fontweight("bold")

    # ── Panel 2: Per-species difficulty ──────────────────────────────────────
    sp_diff = summary["per_species_difficulty"]
    sp_sorted = sorted(sp_diff.items(), key=lambda kv: kv[1]["mean_auroc_overall"])
    sp_names  = [SPECIES_LABELS.get(sp, sp) for sp, _ in sp_sorted]
    sp_aurocs = [info["mean_auroc_overall"] for _, info in sp_sorted]

    colors_sp = ["#e05c4b" if v < 0.75 else "#f5a623" if v < 0.80 else "#7ac47a"
                 for v in sp_aurocs]
    ax_sp.barh(sp_names, sp_aurocs, color=colors_sp, zorder=3)
    ax_sp.axvline(0.75, ls="--", color="#e05c4b", lw=1, alpha=0.7, label="0.75")
    ax_sp.axvline(0.80, ls="--", color="#f5a623", lw=1, alpha=0.7, label="0.80")
    ax_sp.set_xlim(0.5, 1.0)
    ax_sp.set_xlabel("Mean AUROC when held out (all methods)", fontsize=9)
    ax_sp.set_title("Per-Species OOD Difficulty\n(lower = harder to reject)", fontsize=10)
    ax_sp.grid(axis="x", alpha=0.3, zorder=0)
    for i, (val, name) in enumerate(zip(sp_aurocs, sp_names)):
        ax_sp.text(val + 0.005, i, f"{val:.3f}", va="center", fontsize=8)
    hard_patch  = mpatches.Patch(color="#e05c4b", label="Hard (<0.75)")
    med_patch   = mpatches.Patch(color="#f5a623", label="Medium (0.75-0.80)")
    easy_patch  = mpatches.Patch(color="#7ac47a", label="Easy (>0.80)")
    ax_sp.legend(handles=[hard_patch, med_patch, easy_patch], fontsize=7.5, loc="lower right")

    # ── Panel 3: Per-method per-species AUROC heatmap ────────────────────────
    # Collect per-species AUROC by method (aggregated across folds)
    per_sp_recall = summary.get("per_species_difficulty", {})
    all_species_in_diff = [sp for sp, _ in sp_sorted]

    heat_data = []
    for m in methods:
        row = []
        for sp in all_species_in_diff:
            val = per_sp_recall.get(sp, {}).get("mean_auroc_by_method", {}).get(m, float("nan"))
            row.append(val if val is not None else float("nan"))
        heat_data.append(row)
    heat_arr = np.array(heat_data)

    im = ax_heat.imshow(heat_arr, aspect="auto", cmap="RdYlGn", vmin=0.4, vmax=1.0)
    ax_heat.set_xticks(range(len(all_species_in_diff)))
    ax_heat.set_xticklabels([SPECIES_LABELS.get(s, s) for s in all_species_in_diff],
                             rotation=45, ha="right", fontsize=7.5)
    ax_heat.set_yticks(range(len(methods)))
    ax_heat.set_yticklabels([METHOD_LABELS[m] for m in methods], fontsize=9)
    ax_heat.set_title("Per-Species AUROC by Method\n(green=easy to reject, red=hard)", fontsize=10)
    plt.colorbar(im, ax=ax_heat, shrink=0.8, label="AUROC")

    for i in range(len(methods)):
        for j in range(len(all_species_in_diff)):
            v = heat_arr[i, j]
            if np.isfinite(v):
                ax_heat.text(j, i, f"{v:.2f}", ha="center", va="center",
                             fontsize=6.5, color="black" if 0.55 < v < 0.90 else "white")

    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved -> {OUT_PATH}")

    # Console summary
    print(f"\n{'Method':<14} {'AUROC':>10} {'FPR@95':>10} {'AUPR_ood':>10}")
    print("-" * 48)
    for m in methods:
        a  = summary[m]["auroc"]
        fp = summary[m]["fpr95"]
        ap = summary[m]["aupr_ood"]
        print(f"{METHOD_LABELS[m]:<14} {a['mean']:.4f}+/-{a['std']:.4f}"
              f"  {fp['mean']:.4f}  {ap['mean']:.4f}")


if __name__ == "__main__":
    main()
