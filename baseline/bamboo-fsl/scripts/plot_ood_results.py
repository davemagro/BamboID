#!/usr/bin/env python3
"""plot_ood_results.py — Visualize the leave-out-species OOD benchmark.

Reads ONLY the result JSON produced by ``scripts/eval_ood.py`` (per the
"visualize from results only" rule — never re-reads annotated.json or the
dataset; the result file is self-contained).

Figures written to ``<results_dir>/figures/`` (next to the JSON):
    ood_auroc_by_method.png        — the deploy-decision chart (AUROC, std bars)
    ood_fpr95_by_method.png        — FPR@95TPR per method (lower is better)
    ood_score_hist.png             — ID vs OOD score histograms per method (fold 0)
    ood_species_difficulty.png     — mean AUROC when each species is held out

Run from the bamboo-fsl project root::

    python scripts/plot_ood_results.py results/eval_ood_dino_lp/ood_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ["msp", "energy", "mahalanobis", "knn"]
METHOD_LABELS = {
    "msp": "MSP",
    "energy": "Energy",
    "mahalanobis": "Mahalanobis",
    "knn": "kNN",
}
COLORS = {
    "msp": "#1976D2",
    "energy": "#E65100",
    "mahalanobis": "#2E7D32",
    "knn": "#6A1B9A",
}

RC = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.8,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
}


def _bar_metric(results: dict, key: str, title: str, ylabel: str, out: Path) -> None:
    """Bar chart of summary[method][key] mean +/- std, ranked by AUROC order."""
    summary = results["summary"]
    methods = [m for m, _ in summary["ranking_by_auroc"]]
    means = [summary[m][key]["mean"] for m in methods]
    stds = [summary[m][key]["std"] for m in methods]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(methods))
        ax.bar(
            x, means, yerr=stds, capsize=5,
            color=[COLORS[m] for m in methods], alpha=0.9,
        )
        for xi, mean in zip(x, means):
            ax.text(xi, mean, f"{mean:.3f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods])
        ax.set_ylabel(ylabel)
        n_folds = results["config"]["n_folds_run"]
        ax.set_title(f"{title}  (mean ± std over {n_folds} folds)")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"wrote {out}")


def _score_hist(results: dict, out: Path) -> None:
    """ID vs OOD score histograms per method, using fold 0's distributions.

    Fold 0 stores summary stats, not raw scores, so we approximate the spread
    with a normal pdf from (mean, std) of each group — enough to eyeball
    separation and direction. (Raw per-sample scores are intentionally not
    dumped to keep the JSON small.)"""
    fold0 = results["folds"][0]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        for ax, m in zip(axes.ravel(), METHODS):
            st = fold0["methods"][m]
            ids, oods = st["id_score_stats"], st["ood_score_stats"]
            lo = min(ids["min"], oods["min"])
            hi = max(ids["max"], oods["max"])
            xs = np.linspace(lo, hi, 300)

            def _pdf(mu, sd):
                sd = max(sd, 1e-9)
                return np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

            ax.fill_between(xs, _pdf(ids["mean"], ids["std"]), color="#1976D2",
                            alpha=0.4, label="ID (known)")
            ax.fill_between(xs, _pdf(oods["mean"], oods["std"]), color="#C62828",
                            alpha=0.4, label="OOD (held-out)")
            ax.axvline(ids["median"], color="#1976D2", ls="--", lw=1)
            ax.axvline(oods["median"], color="#C62828", ls="--", lw=1)
            ax.set_title(f"{METHOD_LABELS[m]}  (AUROC={st['auroc']:.3f})")
            ax.set_xlabel("OOD score  (higher = more OOD)")
            ax.set_yticks([])
            ax.legend(fontsize=9)
        fig.suptitle(
            f"Score distributions, fold 0  (held out: {', '.join(fold0['holdout_species'])})",
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"wrote {out}")


def _species_difficulty(results: dict, out: Path) -> None:
    """Mean AUROC when each species is held out — lower = harder to reject."""
    diff = results["summary"]["per_species_difficulty"]
    species = list(diff.keys())  # already sorted ascending by hardness
    aurocs = [diff[s]["mean_auroc_overall"] for s in species]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(species) + 1)))
        y = np.arange(len(species))
        colors = ["#C62828" if a < 0.8 else "#2E7D32" for a in aurocs]
        ax.barh(y, aurocs, color=colors, alpha=0.85)
        for yi, a in zip(y, aurocs):
            ax.text(a, yi, f" {a:.3f}", va="center", fontsize=9)
        ax.axvline(0.5, color="#999999", ls=":", lw=1, label="chance (0.5)")
        ax.set_yticks(y)
        ax.set_yticklabels(species)
        ax.set_xlabel("Mean OOD AUROC when held out  (lower = harder to reject)")
        ax.set_xlim(0, 1.02)
        ax.set_title("Per-species OOD difficulty")
        ax.legend(fontsize=9, loc="lower right")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_json", type=Path, help="Path to ood_results.json")
    ap.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir for figures (default: <results_json dir>/figures)",
    )
    args = ap.parse_args()

    with open(args.results_json) as fh:
        results = json.load(fh)

    out_dir = args.out_dir or (args.results_json.parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    _bar_metric(results, "auroc", "OOD detection AUROC by method",
                "AUROC", out_dir / "ood_auroc_by_method.png")
    _bar_metric(results, "fpr95", "FPR@95%TPR by method (lower better)",
                "FPR@95TPR", out_dir / "ood_fpr95_by_method.png")
    _score_hist(results, out_dir / "ood_score_hist.png")
    _species_difficulty(results, out_dir / "ood_species_difficulty.png")


if __name__ == "__main__":
    main()
