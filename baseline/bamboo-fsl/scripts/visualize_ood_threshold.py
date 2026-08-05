"""
Visualize threshold calibration results from eval_ood_threshold_dinov3_vits.

Four panels:
  1. Study 1 — OOD recall @ 5% FRR (dynamic calibration, bar chart)
  2. Study 1 — Dynamic vs static FRR stability (static FRR std = transfer error)
  3. Study 2 — Calibrated tau vs n_known
  4. Study 2 — OOD recall vs n_known

Usage (from bamboo-fsl project root):
    python scripts/visualize_ood_threshold.py
    python scripts/visualize_ood_threshold.py --results results/eval_ood_threshold_dinov3_vits/threshold_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

DEFAULT_RESULTS = (
    Path(__file__).resolve().parent.parent
    / "results" / "eval_ood_threshold_dinov3_vits" / "threshold_results.json"
)
OUT_PATH = DEFAULT_RESULTS.parent / "ood_threshold.png"

METHOD_STYLE = {
    "msp":         {"color": "#e05c4b", "marker": "o", "label": "MSP",         "ls": "-"},
    "energy":      {"color": "#f5a623", "marker": "s", "label": "Energy",       "ls": "--"},
    "entropy":     {"color": "#d4b800", "marker": "P", "label": "Entropy",      "ls": "-."},
    "mahalanobis": {"color": "#7ac47a", "marker": "D", "label": "Mahalanobis",  "ls": ":"},
    "knn":         {"color": "#4a90d9", "marker": "^", "label": "kNN",          "ls": "-."},
    "ncm":         {"color": "#9b59b6", "marker": "v", "label": "NCM",          "ls": "--"},
    "rmd":         {"color": "#2ecc71", "marker": "*", "label": "RMD",          "ls": "-"},
}

# Which methods use logit-space scores (tau drifts with n_way)
LOGIT_METHODS    = {"msp", "energy", "entropy"}
EMBEDDING_METHODS = {"mahalanobis", "knn", "ncm", "rmd"}

REF_BUDGET = 0.05


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    sweep   = data["n_known_sweep"]
    cal     = data["calibration"]
    methods = [m for m in METHOD_STYLE if m in sweep]
    bkey    = f"{REF_BUDGET:.3f}"

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "OOD Threshold Calibration & Scalability — DINOv3 ViT-S+/16 LP\n"
        f"Aggregated queries (n_query=10) · 5-fold · ref_budget={REF_BUDGET}",
        fontsize=13, fontweight="bold",
    )

    ax_recall, ax_static, ax_tau, ax_scale = axes.flat

    # ── Panel 1: OOD recall @ 5% FRR (dynamic) ───────────────────────────────
    recall_dyn = {m: cal[m][bkey]["dynamic"]["ood_recall"] for m in methods}
    sorted_m   = sorted(methods, key=lambda m: recall_dyn[m]["mean"])
    y = np.arange(len(sorted_m))

    bars = ax_recall.barh(
        y,
        [recall_dyn[m]["mean"] for m in sorted_m],
        xerr=[recall_dyn[m]["std"] for m in sorted_m],
        color=[METHOD_STYLE[m]["color"] for m in sorted_m],
        capsize=4, zorder=3,
    )
    ax_recall.set_yticks(y)
    ax_recall.set_yticklabels([METHOD_STYLE[m]["label"] for m in sorted_m], fontsize=10)
    ax_recall.set_xlabel("OOD recall (fraction of held-out species correctly rejected)", fontsize=9)
    ax_recall.set_title(f"Study 1 — OOD Recall @ {int(REF_BUDGET*100)}% FRR\n(dynamic calibration, aggregated queries)", fontsize=10)
    ax_recall.set_xlim(0, 1.12)
    ax_recall.axvline(0.9, ls="--", color="gray", lw=1, alpha=0.5)
    ax_recall.axvline(0.8, ls=":",  color="gray", lw=1, alpha=0.3)
    ax_recall.grid(axis="x", alpha=0.3, zorder=0)
    for i, m in enumerate(sorted_m):
        v = recall_dyn[m]["mean"]
        ax_recall.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5,
                       fontweight="bold" if v == max(recall_dyn[mm]["mean"] for mm in methods) else "normal")

    # ── Panel 2: Static FRR spread (transfer error) ───────────────────────────
    dyn_frr_std = {m: cal[m][bkey]["dynamic"]["realized_frr"]["std"]    for m in methods}
    sta_frr_std = {m: cal[m][bkey]["static_lofo"]["realized_frr"]["std"] for m in methods}
    x = np.arange(len(methods))
    w = 0.35
    ax_static.bar(x - w/2, [dyn_frr_std[m] for m in methods], w,
                  color=[METHOD_STYLE[m]["color"] for m in methods],
                  label="Dynamic (recalibrate per fold)", zorder=3)
    ax_static.bar(x + w/2, [sta_frr_std[m] for m in methods], w,
                  color=[METHOD_STYLE[m]["color"] for m in methods],
                  alpha=0.4, label="Static LOFO (one fixed tau)", zorder=3,
                  hatch="//")
    ax_static.set_xticks(x)
    ax_static.set_xticklabels([METHOD_STYLE[m]["label"] for m in methods],
                               rotation=30, ha="right", fontsize=9)
    ax_static.set_ylabel("FRR std across folds (lower = more stable)", fontsize=9)
    ax_static.set_title("Study 1 — Dynamic vs Static FRR Stability\n(high static std = fixed tau doesn't transfer)", fontsize=10)
    ax_static.axhline(0.05, ls="--", color="gray", lw=1, alpha=0.5, label="5% reference")
    ax_static.legend(fontsize=8)
    ax_static.grid(axis="y", alpha=0.3, zorder=0)

    # ── Panel 3: Tau vs n_known ───────────────────────────────────────────────
    # Normalise logit-based to [0,1] range for readability on one axis;
    # embed-based on secondary axis (they use different units).
    ax_tau2 = ax_tau.twinx()

    for m in methods:
        pts = sorted(sweep[m], key=lambda p: p["n_known"])
        nk   = [p["n_known"] for p in pts]
        tm   = [p["tau"]["mean"] for p in pts]
        ts   = [p["tau"]["std"]  for p in pts]
        st   = METHOD_STYLE[m]
        ax   = ax_tau if m in LOGIT_METHODS else ax_tau2
        ax.plot(nk, tm, color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=2, label=st["label"], zorder=3)
        ax.fill_between(nk,
                        [a - b for a, b in zip(tm, ts)],
                        [a + b for a, b in zip(tm, ts)],
                        color=st["color"], alpha=0.12)

    ax_tau.set_xlabel("Registered species (n_known)", fontsize=9)
    ax_tau.set_ylabel("tau (logit-based: MSP/Energy/Entropy)", fontsize=8, color="#555")
    ax_tau2.set_ylabel("tau (embedding-based: Maha/kNN/NCM/RMD)", fontsize=8, color="#555")
    ax_tau.set_title("Study 2 — Calibrated tau vs n_known\n(flat = static OK; sloped = dynamic required)", fontsize=10)
    nk_ticks = sorted({p["n_known"] for p in sweep[methods[0]]})
    ax_tau.set_xticks(nk_ticks)
    ax_tau.grid(alpha=0.3, zorder=0)
    lines1, labs1 = ax_tau.get_legend_handles_labels()
    lines2, labs2 = ax_tau2.get_legend_handles_labels()
    ax_tau.legend(lines1 + lines2, labs1 + labs2, fontsize=7.5, ncol=2, loc="upper left")

    # ── Panel 4: OOD recall vs n_known ───────────────────────────────────────
    for m in methods:
        pts = sorted(sweep[m], key=lambda p: p["n_known"])
        nk  = [p["n_known"] for p in pts]
        rm  = [p["ood_recall"]["mean"] for p in pts]
        rs  = [p["ood_recall"]["std"]  for p in pts]
        st  = METHOD_STYLE[m]
        ax_scale.plot(nk, rm, color=st["color"], marker=st["marker"], ls=st["ls"],
                      lw=2, label=st["label"], zorder=3)
        ax_scale.fill_between(nk,
                              [a - b for a, b in zip(rm, rs)],
                              [a + b for a, b in zip(rm, rs)],
                              color=st["color"], alpha=0.12)

    ax_scale.set_xlabel("Registered species (n_known)", fontsize=9)
    ax_scale.set_ylabel("OOD recall @ 5% FRR", fontsize=9)
    ax_scale.set_title("Study 2 — OOD Recall vs n_known\n(does rejection power hold as catalog grows?)", fontsize=10)
    ax_scale.set_ylim(-0.05, 1.15)
    ax_scale.set_xticks(nk_ticks)
    ax_scale.axhline(0.9, ls="--", color="gray", lw=1, alpha=0.5)
    ax_scale.axhline(0.7, ls=":",  color="gray", lw=1, alpha=0.3)
    ax_scale.grid(alpha=0.3, zorder=0)
    ax_scale.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
