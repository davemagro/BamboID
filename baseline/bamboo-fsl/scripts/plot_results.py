#!/usr/bin/env python3
"""
plot_results.py — Generate thesis figures from bamboo-fsl experiment results.

Run from the bamboo-fsl project root:
    python scripts/plot_results.py

Output: results/figures/fig{1-5}_*.png
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RESULTS_DIR = Path("results")
FIGURES_DIR  = RESULTS_DIR / "figures"

C_SS = "#1976D2"   # blue   — SimpleShot
C_LP = "#E65100"   # orange — LinearProbe

RC = {
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.grid.axis":    "y",
    "grid.color":        "#DDDDDD",
    "grid.linewidth":    0.8,
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       150,
}

PCT = plt.FuncFormatter(lambda v, _: f"{v:.0f}%")


def load(name):
    p = RESULTS_DIR / name / "eval_results.json"
    if not p.exists():
        print(f"  [skip] {name}")
        return None
    return json.loads(p.read_text())


def pct(v):
    if isinstance(v, (list, tuple)):
        return [x * 100 for x in v]
    return v * 100


def errbars(results):
    lo = [pct(r["accuracy_mean"] - r["accuracy_ci_lo"]) for r in results]
    hi = [pct(r["accuracy_ci_hi"] - r["accuracy_mean"]) for r in results]
    return [lo, hi]


def save_fig(fig, name):
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


# ── Figure 1: Backbone x Classifier x Checkpoint ─────────────────────────────
def fig1_backbone_comparison():
    print("Fig 1: Backbone comparison")
    specs = [
        ("ResNet-50\nOTS",  "eval_r50_ots_simpleshot",  "eval_r50_ots_linearprobe"),
        ("ResNet-50\nFT",   "eval_r50_ft_simpleshot",   "eval_r50_ft_linearprobe"),
        ("DINO ViT-S\nOTS", "eval_dino_ots_simpleshot", "eval_dino_ots_linearprobe"),
        ("DINO ViT-S\nFT",  "eval_dino_ft_simpleshot",  "eval_dino_ft_linearprobe"),
    ]

    labels, ss_res, lp_res = [], [], []
    for label, ss_name, lp_name in specs:
        ss, lp = load(ss_name), load(lp_name)
        if ss is None or lp is None:
            continue
        labels.append(label)
        ss_res.append(ss)
        lp_res.append(lp)

    if not labels:
        print("  No data — skipping")
        return

    x = np.arange(len(labels))
    w = 0.35
    ss_means = [pct(r["accuracy_mean"]) for r in ss_res]
    lp_means = [pct(r["accuracy_mean"]) for r in lp_res]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 5.5))

        ax.bar(x - w/2, ss_means, w, color=C_SS, alpha=0.85, label="SimpleShot",
               yerr=errbars(ss_res), capsize=4,
               error_kw={"elinewidth": 1.2, "ecolor": "#555555"})
        ax.bar(x + w/2, lp_means, w, color=C_LP, alpha=0.85, label="LinearProbe",
               yerr=errbars(lp_res), capsize=4,
               error_kw={"elinewidth": 1.2, "ecolor": "#555555"})

        # Value labels on each bar
        for xpos, means in [(x - w/2, ss_means), (x + w/2, lp_means)]:
            for xi, m in zip(xpos, means):
                ax.text(xi, m + 0.7, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5)

        # Shade DINO region
        dino_idx = [i for i, l in enumerate(labels) if "DINO" in l]
        if dino_idx:
            ax.axvspan(dino_idx[0] - 0.5, dino_idx[-1] + 0.5,
                       alpha=0.07, color="#4CAF50", zorder=0)
            mid = (dino_idx[0] + dino_idx[-1]) / 2
            ax.text(mid, 81.5, "DINO ViT-S", ha="center", fontsize=10,
                    color="#2E7D32", style="italic")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Backbone x Classifier x Checkpoint\n"
                     "(4-way 5-shot 15-query, val split, 600 episodes)")
        ax.set_ylim(55, 84)
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="upper left")
        fig.tight_layout()
        save_fig(fig, "fig1_backbone_comparison.png")


# ── Figure 2: Aggregation Benefit ─────────────────────────────────────────────
def fig2_aggregation_benefit():
    print("Fig 2: Aggregation benefit")
    nq = [1, 3, 5]
    specs = {
        ("SS", 10): ["eval_dino_ots_simpleshot_10s1q_agg",
                     "eval_dino_ots_simpleshot_10s3q_agg",
                     "eval_dino_ots_simpleshot_10s5q_agg"],
        ("LP", 10): ["eval_dino_ots_lp_10s1q_agg",
                     "eval_dino_ots_lp_10s3q_agg",
                     "eval_dino_ots_lp_10s5q_agg"],
        ("SS", 20): ["eval_dino_ots_simpleshot_20s1q_agg",
                     "eval_dino_ots_simpleshot_20s3q_agg",
                     "eval_dino_ots_simpleshot_20s5q_agg"],
        ("LP", 20): ["eval_dino_ots_lp_20s1q_agg",
                     "eval_dino_ots_lp_20s3q_agg",
                     "eval_dino_ots_lp_20s5q_agg"],
    }
    line_kw = {
        ("SS", 10): dict(color=C_SS, linestyle="-",  marker="o", linewidth=2),
        ("LP", 10): dict(color=C_LP, linestyle="-",  marker="s", linewidth=2),
        ("SS", 20): dict(color=C_SS, linestyle="--", marker="o", linewidth=2, alpha=0.7),
        ("LP", 20): dict(color=C_LP, linestyle="--", marker="s", linewidth=2, alpha=0.7),
    }
    line_labels = {
        ("SS", 10): "SimpleShot,  k=10",
        ("LP", 10): "LinearProbe, k=10",
        ("SS", 20): "SimpleShot,  k=20",
        ("LP", 20): "LinearProbe, k=20",
    }

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(8, 5))
        for key, names in specs.items():
            res = [load(n) for n in names]
            if any(r is None for r in res):
                continue
            means = [pct(r["accuracy_mean"]) for r in res]
            ax.errorbar(nq, means, yerr=errbars(res), label=line_labels[key],
                        capsize=4, markersize=7, **line_kw[key])

        ax.set_xticks(nq)
        ax.set_xlabel("Query images averaged per prediction")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Effect of Query Aggregation\n"
                     "(DINO OTS, 4-way, all 13 classes, 600 episodes)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_fig(fig, "fig2_aggregation_benefit.png")


# ── Figure 3: N-way Difficulty ────────────────────────────────────────────────
def fig3_nway_difficulty():
    print("Fig 3: N-way difficulty")
    n_ways = [3, 5, 10, 13]
    specs = {
        ("SS", True):  [f"eval_dino_ots_simpleshot_{w}way_10s5q_agg" for w in n_ways],
        ("LP", True):  [f"eval_dino_ots_lp_{w}way_10s5q_agg"         for w in n_ways],
        ("SS", False): [f"eval_dino_ots_simpleshot_{w}way_10s5q"      for w in n_ways],
        ("LP", False): [f"eval_dino_ots_lp_{w}way_10s5q"              for w in n_ways],
    }
    line_kw = {
        ("SS", True):  dict(color=C_SS, linestyle="-",  marker="o", linewidth=2.5),
        ("LP", True):  dict(color=C_LP, linestyle="-",  marker="s", linewidth=2.5),
        ("SS", False): dict(color=C_SS, linestyle="--", marker="o", linewidth=1.5, alpha=0.55),
        ("LP", False): dict(color=C_LP, linestyle="--", marker="s", linewidth=1.5, alpha=0.55),
    }
    line_labels = {
        ("SS", True):  "SimpleShot + aggregation (x5)",
        ("LP", True):  "LinearProbe + aggregation (x5)",
        ("SS", False): "SimpleShot (per-image)",
        ("LP", False): "LinearProbe (per-image)",
    }

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(8, 5))
        for key, names in specs.items():
            res = [load(n) for n in names]
            if any(r is None for r in res):
                continue
            means = [pct(r["accuracy_mean"]) for r in res]
            ax.errorbar(n_ways, means, yerr=errbars(res), label=line_labels[key],
                        capsize=4, markersize=7, **line_kw[key])

        ax.set_xticks(n_ways)
        ax.set_xticklabels([f"{w}-way" for w in n_ways])
        ax.set_xlabel("Number of species (n-way)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Scaling with Number of Classes\n"
                     "(DINO OTS, k=10-shot, 5-query, 600 episodes)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower left")
        fig.tight_layout()
        save_fig(fig, "fig3_nway_difficulty.png")


# ── Figure 4: K-shot Effect ───────────────────────────────────────────────────
def fig4_kshot_effect():
    print("Fig 4: K-shot effect")
    nq = [1, 3, 5]
    specs = {
        ("SS", 10): ["eval_dino_ots_simpleshot_10s1q_agg",
                     "eval_dino_ots_simpleshot_10s3q_agg",
                     "eval_dino_ots_simpleshot_10s5q_agg"],
        ("SS", 20): ["eval_dino_ots_simpleshot_20s1q_agg",
                     "eval_dino_ots_simpleshot_20s3q_agg",
                     "eval_dino_ots_simpleshot_20s5q_agg"],
        ("LP", 10): ["eval_dino_ots_lp_10s1q_agg",
                     "eval_dino_ots_lp_10s3q_agg",
                     "eval_dino_ots_lp_10s5q_agg"],
        ("LP", 20): ["eval_dino_ots_lp_20s1q_agg",
                     "eval_dino_ots_lp_20s3q_agg",
                     "eval_dino_ots_lp_20s5q_agg"],
    }

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

        for ax, clf in zip(axes, ["SS", "LP"]):
            base_c = C_SS if clf == "SS" else C_LP
            ax.set_title("SimpleShot" if clf == "SS" else "LinearProbe")

            for k, color, ls, mrk in [(10, base_c, "-", "o"), (20, "#444444", "--", "^")]:
                res = [load(n) for n in specs[(clf, k)]]
                if any(r is None for r in res):
                    continue
                means = [pct(r["accuracy_mean"]) for r in res]
                ax.errorbar(nq, means, yerr=errbars(res),
                            label=f"k={k} gallery shots",
                            color=color, linestyle=ls, marker=mrk,
                            linewidth=2, markersize=7, capsize=4)
                for xi, m in zip(nq, means):
                    ax.annotate(f"{m:.1f}%", (xi, m),
                                textcoords="offset points", xytext=(0, 9),
                                ha="center", fontsize=8.5)

            ax.set_xticks(nq)
            ax.set_xlabel("Query images per prediction")
            ax.legend(loc="lower right")

        axes[0].set_ylabel("Accuracy (%)")
        axes[0].yaxis.set_major_formatter(PCT)
        fig.suptitle("Effect of Gallery Size (k-shot)\n"
                     "(DINO OTS, 4-way, aggregated, 600 episodes)")
        fig.tight_layout()
        save_fig(fig, "fig4_kshot_effect.png")


# ── Figure 5: Episode Accuracy Distribution ───────────────────────────────────
def fig5_episode_distribution():
    print("Fig 5: Episode accuracy distribution")
    candidates = [
        ("SS 4-way\n(per-image)",  "eval_dino_ots_simpleshot_10s5q",           C_SS, 0.45),
        ("SS 4-way\n(agg x5)",     "eval_dino_ots_simpleshot_10s5q_agg",        C_SS, 0.90),
        ("LP 4-way\n(per-image)",  "eval_dino_ots_lp_10s5q",                    C_LP, 0.45),
        ("LP 4-way\n(agg x5)",     "eval_dino_ots_lp_10s5q_agg",               C_LP, 0.90),
        ("SS 13-way\n(per-image)", "eval_dino_ots_simpleshot_13way_10s5q",      C_SS, 0.45),
        ("SS 13-way\n(agg x5)",    "eval_dino_ots_simpleshot_13way_10s5q_agg",  C_SS, 0.90),
        ("LP 13-way\n(per-image)", "eval_dino_ots_lp_13way_10s5q",              C_LP, 0.45),
        ("LP 13-way\n(agg x5)",    "eval_dino_ots_lp_13way_10s5q_agg",          C_LP, 0.90),
    ]

    labels, dists, colors, alphas = [], [], [], []
    for label, name, c, a in candidates:
        d = load(name)
        if d is None or "per_episode_acc" not in d:
            continue
        labels.append(label)
        dists.append([pct(v) for v in d["per_episode_acc"]])
        colors.append(c)
        alphas.append(a)

    if not dists:
        print("  No per_episode_acc data — skipping")
        return

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.4), 5.5))

        bp = ax.boxplot(dists, tick_labels=labels, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 2},
                        whiskerprops={"linewidth": 1.2},
                        capprops={"linewidth": 1.2},
                        flierprops={"marker": ".", "markersize": 3, "alpha": 0.35})

        for patch, c, a in zip(bp["boxes"], colors, alphas):
            patch.set_facecolor(c)
            patch.set_alpha(a)

        # Section divider between 4-way and 13-way groups
        n_4way = sum(1 for l in labels if "4-way" in l)
        if 0 < n_4way < len(labels):
            all_vals = [v for d in dists for v in d]
            y_min, y_max = min(all_vals) - 5, max(all_vals) + 8
            ax.set_ylim(y_min, y_max)
            ax.axvline(n_4way + 0.5, color="#AAAAAA", linewidth=1.2, linestyle=":")
            center_4  = (1 + n_4way) / 2
            center_13 = (n_4way + 1 + len(labels)) / 2
            for cx, txt in [(center_4, "4-way"), (center_13, "13-way")]:
                ax.text(cx, y_max - 1, txt, ha="center", va="top",
                        fontsize=9, color="#555555", style="italic")

        ax.set_ylabel("Episode Accuracy (%)")
        ax.set_title("Episode Accuracy Distribution  (DINO OTS, 600 episodes per setting)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(handles=[
            mpatches.Patch(facecolor=C_SS, alpha=0.90, label="SimpleShot (agg x5)"),
            mpatches.Patch(facecolor=C_SS, alpha=0.45, label="SimpleShot (per-image)"),
            mpatches.Patch(facecolor=C_LP, alpha=0.90, label="LinearProbe (agg x5)"),
            mpatches.Patch(facecolor=C_LP, alpha=0.45, label="LinearProbe (per-image)"),
        ], loc="lower right")
        fig.tight_layout()
        save_fig(fig, "fig5_episode_distribution.png")


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {FIGURES_DIR}/\n")
    fig1_backbone_comparison()
    fig2_aggregation_benefit()
    fig3_nway_difficulty()
    fig4_kshot_effect()
    fig5_episode_distribution()
    print("\nDone.")
