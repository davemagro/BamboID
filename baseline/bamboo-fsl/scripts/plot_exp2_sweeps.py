#!/usr/bin/env python3
"""
plot_exp2_sweeps.py -- Experiment 2 sweep visualizations (DINOv3 ViT-S+/16 LP).

Reads eval_results.json from results/<experiment_name>/ and produces:
  results/figures/exp2_kshot_sweep.png   -- accuracy vs k-shot
  results/figures/exp2_nway_sweep.png    -- accuracy vs n-way
  results/figures/exp2_query_sweep.png   -- accuracy vs n-query (agg=T vs agg=F)

Run from bamboo-fsl project root:
    python scripts/plot_exp2_sweeps.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CANONICAL = "eval_backbone_dinov3_vits_lp_13w10s5q_agg"

# ── Experiment name → (k_shot, n_way, n_query, aggregate_query) ──────────────
KSHOT_SWEEP = [
    ("eval_p1_dinov3_vits_lp_13w1s5q_agg",   1),
    ("eval_p1_dinov3_vits_lp_13w3s5q_agg",   3),
    ("eval_p1_dinov3_vits_lp_13w5s5q_agg",   5),
    (CANONICAL,                               10),
    ("eval_p1_dinov3_vits_lp_13w20s5q_agg",  20),
]

NWAY_SWEEP = [
    ("eval_p1_dinov3_vits_lp_3w10s5q_agg",   3),
    ("eval_p1_dinov3_vits_lp_5w10s5q_agg",   5),
    ("eval_p1_dinov3_vits_lp_10w10s5q_agg",  10),
    (CANONICAL,                               13),
]

QUERY_SWEEP_AGG = [
    ("eval_p1_dinov3_vits_lp_13w10s1q_agg",  1),
    ("eval_p1_dinov3_vits_lp_13w10s3q_agg",  3),
    (CANONICAL,                               5),
    ("eval_p1_dinov3_vits_lp_13w10s10q_agg", 10),
]

QUERY_SWEEP_NOAGG = [
    ("eval_p1_dinov3_vits_lp_13w10s1q",  1),
    ("eval_p1_dinov3_vits_lp_13w10s3q",  3),
    ("eval_p1_dinov3_vits_lp_13w10s5q",  5),
    ("eval_p1_dinov3_vits_lp_13w10s10q", 10),
]


def load(name: str) -> dict:
    path = RESULTS_DIR / name / "eval_results.json"
    if not path.exists():
        raise FileNotFoundError(f"Result not found: {path}")
    with open(path) as f:
        return json.load(f)


def load_sweep(pairs: list[tuple[str, int]]) -> tuple[list[int], list[float], list[float], list[float]]:
    xs, means, lo, hi = [], [], [], []
    for name, x in pairs:
        d = load(name)
        xs.append(x)
        means.append(d["accuracy_mean"] * 100)
        lo.append(d["accuracy_ci_lo"] * 100)
        hi.append(d["accuracy_ci_hi"] * 100)
    return xs, means, lo, hi


STYLE = dict(linewidth=2, markersize=7, capsize=4)
ACCENT = "#2563EB"   # blue
GREEN  = "#16A34A"
ORANGE = "#EA580C"


def _err(means, lo, hi):
    return [
        [m - l for m, l in zip(means, lo)],
        [h - m for m, h in zip(means, hi)],
    ]


# ── Figure 1: k-shot sweep ────────────────────────────────────────────────────
def plot_kshot():
    xs, means, lo, hi = load_sweep(KSHOT_SWEEP)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(xs, means, yerr=_err(means, lo, hi),
                color=ACCENT, marker="o", **STYLE, label="DINOv3 ViT-S+/16 LP")
    ax.fill_between(xs,
                    [l for l in lo],
                    [h for h in hi],
                    color=ACCENT, alpha=0.12)
    ax.set_xlabel("Gallery size k (images per species)")
    ax.set_ylabel("Mean episode accuracy (%)")
    ax.set_title("k-Shot Sweep — 13-way, q=5, aggregated\nDINOv3 ViT-S+/16 LP, 600 episodes, seed=42")
    ax.set_xticks(xs)
    ax.set_ylim(40, 102)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(framealpha=0.8)
    for x, m in zip(xs, means):
        ax.annotate(f"{m:.2f}%", (x, m), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    fig.tight_layout()
    out = FIGURES_DIR / "exp2_kshot_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 2: n-way sweep ─────────────────────────────────────────────────────
def plot_nway():
    xs, means, lo, hi = load_sweep(NWAY_SWEEP)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(xs, means, yerr=_err(means, lo, hi),
                color=GREEN, marker="s", **STYLE, label="DINOv3 ViT-S+/16 LP")
    ax.fill_between(xs, lo, hi, color=GREEN, alpha=0.12)
    ax.set_xlabel("Number of classes (n-way)")
    ax.set_ylabel("Mean episode accuracy (%)")
    ax.set_title("n-Way Sweep — k=10, q=5, aggregated\nDINOv3 ViT-S+/16 LP, 600 episodes, seed=42")
    ax.set_xticks(xs)
    ax.set_ylim(85, 102)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(framealpha=0.8)
    for x, m in zip(xs, means):
        ax.annotate(f"{m:.2f}%", (x, m), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    fig.tight_layout()
    out = FIGURES_DIR / "exp2_nway_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 3: query sweep (agg vs no-agg) ────────────────────────────────────
def plot_query():
    xs_a, means_a, lo_a, hi_a = load_sweep(QUERY_SWEEP_AGG)
    xs_n, means_n, lo_n, hi_n = load_sweep(QUERY_SWEEP_NOAGG)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.errorbar(xs_a, means_a, yerr=_err(means_a, lo_a, hi_a),
                color=ACCENT, marker="o", **STYLE, label="Aggregated (agg=True)")
    ax.fill_between(xs_a, lo_a, hi_a, color=ACCENT, alpha=0.12)

    ax.errorbar(xs_n, means_n, yerr=_err(means_n, lo_n, hi_n),
                color=ORANGE, marker="^", linestyle="--", **STYLE,
                label="Per-image (agg=False)")
    ax.fill_between(xs_n, lo_n, hi_n, color=ORANGE, alpha=0.12)

    ax.set_xlabel("Number of query images per episode")
    ax.set_ylabel("Mean episode accuracy (%)")
    ax.set_title("Query Count × Aggregation Sweep — 13-way, k=10\nDINOv3 ViT-S+/16 LP, 600 episodes, seed=42")
    ax.set_xticks(sorted(set(xs_a) | set(xs_n)))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(framealpha=0.8)
    for x, m in zip(xs_a, means_a):
        ax.annotate(f"{m:.2f}%", (x, m), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=ACCENT)
    for x, m in zip(xs_n, means_n):
        ax.annotate(f"{m:.2f}%", (x, m), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color=ORANGE)
    fig.tight_layout()
    out = FIGURES_DIR / "exp2_query_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_kshot()
    plot_nway()
    plot_query()
    print("Done.")
