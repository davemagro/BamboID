#!/usr/bin/env python3
"""
plot_backbone_comparison.py — Visualize the Phase 1 Step A backbone x classifier sweep
produced by ``scripts/run_backbone_comparison.sh`` (5 backbones x {SS+ctr, SS-noctr, LP}).

Run from the bamboo-fsl project root:
    python scripts/plot_backbone_comparison.py

Outputs (under ``results/figures/``):
    backbone_grouped_bars.png        — 5 backbones x 3 variants, with 95% CIs
    backbone_ranked.png              — all 15 runs ranked, winner highlighted
    backbone_episode_distribution.png — per-episode accuracy boxplots (stability check)
    backbone_summary.csv             — flat table of all 15 runs
    backbone_summary.md              — same, rendered as a markdown table for notes
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

# ── Backbones (ordered for plotting) ─────────────────────────────────────────
BACKBONES = [
    ("resnet50",        "ResNet-50",        "CNN sup.",   2048),
    ("efficientnet_b0", "EfficientNet-B0",  "CNN sup.",   1280),
    ("mobilenet_v3",    "MobileNet-V3-L",   "CNN sup.",    960),
    ("dino_vits",       "DINO ViT-S/16",    "SSL v1",      384),
    ("dinov2_vits",     "DINOv2 ViT-S/14",  "SSL v2",      384),
]

# ── Classifier variants ──────────────────────────────────────────────────────
# (suffix-in-name, display label, colour)
VARIANTS = [
    ("ss",       "SimpleShot (centered)",    "#1976D2"),
    ("ss_noctr", "SimpleShot (no centering)", "#42A5F5"),
    ("lp",       "LinearProbe",              "#E65100"),
]

SUFFIX = "13w10s5q_agg"  # the canonical setting used by the runner script

PCT = plt.FuncFormatter(lambda v, _: f"{v:.0f}%")

RC = {
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.grid.axis":    "y",
    "grid.color":        "#DDDDDD",
    "grid.linewidth":    0.8,
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    13,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       150,
}


def exp_name(backbone_key: str, variant_key: str) -> str:
    return f"eval_backbone_{backbone_key}_{variant_key}_{SUFFIX}"


def load(name: str) -> Optional[dict]:
    p = RESULTS_DIR / name / "eval_results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def pct(v):
    if isinstance(v, (list, tuple)):
        return [x * 100 for x in v]
    return v * 100


def err_lohi(r: dict) -> tuple[float, float]:
    """Return (low_err, high_err) in percentage points for asymmetric errorbar."""
    return (
        pct(r["accuracy_mean"] - r["accuracy_ci_lo"]),
        pct(r["accuracy_ci_hi"] - r["accuracy_mean"]),
    )


def save_fig(fig, name: str) -> None:
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def gather() -> dict[tuple[str, str], dict]:
    """Load every available result. Missing runs are simply omitted."""
    data: dict[tuple[str, str], dict] = {}
    missing: list[str] = []
    for bkey, _, _, _ in BACKBONES:
        for vkey, _, _ in VARIANTS:
            name = exp_name(bkey, vkey)
            r = load(name)
            if r is None:
                missing.append(name)
            else:
                data[(bkey, vkey)] = r
    if missing:
        print(f"  [warn] {len(missing)} run(s) missing:")
        for n in missing:
            print(f"         - {n}")
    return data


# ── Plot 1: grouped bar chart ────────────────────────────────────────────────
def plot_grouped_bars(data: dict[tuple[str, str], dict]) -> None:
    print("Plot 1: grouped bars (backbone x variant)")
    n_b = len(BACKBONES)
    n_v = len(VARIANTS)
    x = np.arange(n_b)
    w = 0.80 / n_v

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(11, 6))

        all_means = []
        for vi, (vkey, vlabel, vcolor) in enumerate(VARIANTS):
            means, errs_lo, errs_hi = [], [], []
            for bkey, _, _, _ in BACKBONES:
                r = data.get((bkey, vkey))
                if r is None:
                    means.append(np.nan)
                    errs_lo.append(0.0)
                    errs_hi.append(0.0)
                else:
                    means.append(pct(r["accuracy_mean"]))
                    lo, hi = err_lohi(r)
                    errs_lo.append(lo)
                    errs_hi.append(hi)
            all_means.extend([m for m in means if not np.isnan(m)])
            offset = (vi - (n_v - 1) / 2) * w
            bars = ax.bar(
                x + offset, means, w,
                color=vcolor, alpha=0.88, label=vlabel,
                yerr=[errs_lo, errs_hi], capsize=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#555555"},
            )
            for xi, m in zip(x + offset, means):
                if np.isnan(m):
                    continue
                ax.text(xi, m + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=8)

        # Highlight the winning backbone (max mean across all variants)
        best_b_idx = -1
        best_mean = -1.0
        for bi, (bkey, _, _, _) in enumerate(BACKBONES):
            for vkey, _, _ in VARIANTS:
                r = data.get((bkey, vkey))
                if r is not None and pct(r["accuracy_mean"]) > best_mean:
                    best_mean = pct(r["accuracy_mean"])
                    best_b_idx = bi
        if best_b_idx >= 0:
            ax.axvspan(best_b_idx - 0.5, best_b_idx + 0.5,
                       alpha=0.08, color="#4CAF50", zorder=0)

        ax.set_xticks(x)
        ax.set_xticklabels([b[1] for b in BACKBONES])
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Backbone x Classifier — Phase 1 Step A\n"
                     "13-way 10-shot 5-query aggregated, eval_split=all, 600 episodes")
        if all_means:
            ylo = max(0, min(all_means) - 5)
            yhi = min(100, max(all_means) + 6)
            ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right", framealpha=0.95)
        fig.tight_layout()
        save_fig(fig, "backbone_grouped_bars.png")


# ── Plot 2: ranked horizontal bars (all 15) ──────────────────────────────────
def plot_ranked(data: dict[tuple[str, str], dict]) -> None:
    print("Plot 2: ranked horizontal bars")
    rows = []
    color_for_variant = {v[0]: v[2] for v in VARIANTS}
    label_for_variant = {v[0]: v[1] for v in VARIANTS}
    label_for_backbone = {b[0]: b[1] for b in BACKBONES}

    for (bkey, vkey), r in data.items():
        rows.append({
            "label":   f"{label_for_backbone[bkey]} — {label_for_variant[vkey]}",
            "mean":    pct(r["accuracy_mean"]),
            "ci":      err_lohi(r),
            "color":   color_for_variant[vkey],
        })
    if not rows:
        print("  No data — skipping")
        return
    rows.sort(key=lambda d: d["mean"])

    labels = [d["label"] for d in rows]
    means  = [d["mean"]  for d in rows]
    errs_lo = [d["ci"][0] for d in rows]
    errs_hi = [d["ci"][1] for d in rows]
    colors  = [d["color"] for d in rows]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(rows) + 1.5)))
        y = np.arange(len(rows))
        ax.barh(y, means, color=colors, alpha=0.88,
                xerr=[errs_lo, errs_hi], capsize=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#555555"})
        for yi, m in zip(y, means):
            ax.text(m + 0.4, yi, f"{m:.2f}%", va="center", fontsize=9)

        # Highlight the winner
        ax.barh(y[-1], means[-1], color=colors[-1], alpha=1.0,
                edgecolor="#2E7D32", linewidth=2.5)

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Accuracy (%)")
        ax.grid(True, axis="x", color="#DDDDDD")
        ax.grid(False, axis="y")
        ax.set_title("All Runs Ranked — Best Highlighted")
        ax.xaxis.set_major_formatter(PCT)
        ax.set_xlim(max(0, min(means) - 5), min(100, max(means) + 6))
        ax.legend(handles=[mpatches.Patch(color=v[2], label=v[1]) for v in VARIANTS],
                  loc="lower right")
        fig.tight_layout()
        save_fig(fig, "backbone_ranked.png")


# ── Plot 3: per-episode distribution (stability) ─────────────────────────────
def plot_episode_distribution(data: dict[tuple[str, str], dict]) -> None:
    print("Plot 3: per-episode accuracy distribution")
    label_for_backbone = {b[0]: b[1] for b in BACKBONES}
    color_for_variant  = {v[0]: v[2] for v in VARIANTS}

    entries = []
    for (bkey, vkey), r in data.items():
        if "per_episode_acc" not in r:
            continue
        entries.append({
            "label":  f"{label_for_backbone[bkey]}\n{vkey.upper().replace('_', '-')}",
            "dist":   [pct(v) for v in r["per_episode_acc"]],
            "mean":   pct(r["accuracy_mean"]),
            "color":  color_for_variant[vkey],
        })
    if not entries:
        print("  No per_episode_acc — skipping")
        return
    entries.sort(key=lambda d: d["mean"])

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(max(10, 0.7 * len(entries) + 2), 6))
        bp = ax.boxplot(
            [e["dist"] for e in entries],
            tick_labels=[e["label"] for e in entries],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.8},
            whiskerprops={"linewidth": 1.0},
            capprops={"linewidth": 1.0},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.3},
        )
        for patch, e in zip(bp["boxes"], entries):
            patch.set_facecolor(e["color"])
            patch.set_alpha(0.75)

        ax.set_ylabel("Episode Accuracy (%)")
        ax.set_title("Per-Episode Accuracy Distribution  (600 episodes per run, sorted by mean)")
        ax.yaxis.set_major_formatter(PCT)
        ax.tick_params(axis="x", labelrotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.legend(handles=[mpatches.Patch(color=v[2], alpha=0.75, label=v[1])
                           for v in VARIANTS], loc="lower right")
        fig.tight_layout()
        save_fig(fig, "backbone_episode_distribution.png")


# ── Summary table (CSV + Markdown) ───────────────────────────────────────────
def write_summary(data: dict[tuple[str, str], dict]) -> None:
    print("Summary table")
    label_for_backbone = {b[0]: b[1] for b in BACKBONES}
    feat_dim_for_backbone = {b[0]: b[3] for b in BACKBONES}
    label_for_variant  = {v[0]: v[1] for v in VARIANTS}

    rows = []
    for (bkey, vkey), r in data.items():
        per_ep = r.get("per_episode_acc", [])
        std = float(np.std(per_ep)) * 100 if per_ep else float("nan")
        rows.append({
            "backbone":   label_for_backbone[bkey],
            "feat_dim":   feat_dim_for_backbone[bkey],
            "classifier": label_for_variant[vkey],
            "accuracy":   pct(r["accuracy_mean"]),
            "ci_lo":      pct(r["accuracy_ci_lo"]),
            "ci_hi":      pct(r["accuracy_ci_hi"]),
            "std":        std,
            "elapsed_s":  r.get("elapsed_s", float("nan")),
            "experiment": r.get("experiment_name", ""),
        })
    rows.sort(key=lambda d: -d["accuracy"])

    # CSV
    csv_path = FIGURES_DIR / "backbone_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["backbone", "feat_dim", "classifier", "accuracy",
                            "ci_lo", "ci_hi", "std", "elapsed_s", "experiment"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  -> {csv_path}")

    # Markdown
    md_path = FIGURES_DIR / "backbone_summary.md"
    lines = [
        "# Backbone Comparison — Phase 1 Step A",
        "",
        "Setting: 13-way 10-shot 5-query aggregated, eval_split=all, 600 episodes.",
        "Sorted by accuracy (descending). Winner shown first.",
        "",
        "| Rank | Backbone | Feat dim | Classifier | Accuracy | 95% CI | Per-episode std | Time (s) |",
        "|---:|:---|---:|:---|---:|:---|---:|---:|",
    ]
    for i, r in enumerate(rows, start=1):
        ci = f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
        lines.append(
            f"| {i} | {r['backbone']} | {r['feat_dim']} | {r['classifier']} "
            f"| **{r['accuracy']:.2f}%** | {ci} | {r['std']:.2f} | {r['elapsed_s']:.0f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> {md_path}")

    if rows:
        winner = rows[0]
        print(
            f"\n  Winner: {winner['backbone']} + {winner['classifier']} "
            f"-> {winner['accuracy']:.2f}% "
            f"[{winner['ci_lo']:.2f}, {winner['ci_hi']:.2f}]"
        )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {FIGURES_DIR}/\n")
    data = gather()
    if not data:
        print("\nNo results loaded. Run scripts/run_backbone_comparison.sh first.")
        return
    print()
    plot_grouped_bars(data)
    plot_ranked(data)
    plot_episode_distribution(data)
    print()
    write_summary(data)
    print("\nDone.")


if __name__ == "__main__":
    main()
