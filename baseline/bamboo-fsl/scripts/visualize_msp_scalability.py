"""
Visualize MSP scalability curves from eval_ood_threshold results.

Plots tau and OOD recall vs n_known for all four OOD methods,
using the sweep data already stored in threshold_results.json.

Usage (from bamboo-fsl project root):
    python scripts/visualize_msp_scalability.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "eval_ood_threshold_dinov3_vits" / "threshold_results.json"
OUT_PATH     = Path(__file__).resolve().parent.parent / "results" / "eval_ood_threshold_dinov3_vits" / "msp_scalability.png"

METHOD_STYLE = {
    "msp":          {"color": "#e05c4b", "marker": "o", "label": "MSP",          "ls": "-"},
    "energy":       {"color": "#f5a623", "marker": "s", "label": "Energy",        "ls": "--"},
    "knn":          {"color": "#4a90d9", "marker": "^", "label": "kNN",           "ls": "-."},
    "mahalanobis":  {"color": "#7ac47a", "marker": "D", "label": "Mahalanobis",   "ls": ":"},
}

REF_BUDGET = 0.05


def _extract(sweep_data: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (n_known, tau_mean, tau_std, ood_recall_mean, ood_recall_std)."""
    pts = sorted(sweep_data, key=lambda p: p["n_known"])
    n_known      = np.array([p["n_known"]              for p in pts])
    tau_mean     = np.array([p["tau"]["mean"]           for p in pts])
    tau_std      = np.array([p["tau"]["std"]            for p in pts])
    recall_mean  = np.array([p["ood_recall"]["mean"]    for p in pts])
    recall_std   = np.array([p["ood_recall"]["std"]     for p in pts])
    return n_known, tau_mean, tau_std, recall_mean, recall_std


def main() -> None:
    with open(RESULTS_PATH) as f:
        data = json.load(f)

    sweep = data["n_known_sweep"]
    methods = [m for m in ["msp", "energy", "knn", "mahalanobis"] if m in sweep and sweep[m]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"OOD Rejection vs Registered-Species Count\n"
        f"(DINOv3 ViT-S+/16 LP · 5-fold · ref budget={REF_BUDGET})",
        fontsize=13, fontweight="bold",
    )

    ax_tau, ax_rec = axes

    for m in methods:
        st = METHOD_STYLE[m]
        n_known, tau_mean, tau_std, recall_mean, recall_std = _extract(sweep[m])

        # ── Left: tau vs n_known ──────────────────────────────────────────────
        # Normalise tau to [0,1] for MSP/Energy so all methods fit one axis.
        # kNN and Mahalanobis use a secondary note instead.
        if m in ("msp", "energy"):
            ax_tau.plot(n_known, tau_mean, color=st["color"], marker=st["marker"],
                        ls=st["ls"], lw=2, label=st["label"], zorder=3)
            ax_tau.fill_between(n_known, tau_mean - tau_std, tau_mean + tau_std,
                                color=st["color"], alpha=0.15)

        # ── Right: OOD recall vs n_known ─────────────────────────────────────
        ax_rec.plot(n_known, recall_mean, color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=2, label=st["label"], zorder=3)
        ax_rec.fill_between(n_known, recall_mean - recall_std, recall_mean + recall_std,
                            color=st["color"], alpha=0.15)

    # ── Tau panel formatting ──────────────────────────────────────────────────
    ax_tau.set_title("Calibrated Threshold τ vs n_known\n(MSP & Energy only — logit-based, same scale)")
    ax_tau.set_xlabel("Registered species (n_known)")
    ax_tau.set_ylabel("τ  (MSP: fraction; Energy: log-sum-exp units)")
    ax_tau.set_xticks(sorted({p["n_known"] for m in methods for p in sweep[m]}))
    ax_tau.grid(True, alpha=0.3)
    ax_tau.legend(fontsize=10)

    # Annotate the drift direction
    msp_pts = sorted(sweep["msp"], key=lambda p: p["n_known"])
    n_lo, tau_lo = msp_pts[0]["n_known"], msp_pts[0]["tau"]["mean"]
    n_hi, tau_hi = msp_pts[-1]["n_known"], msp_pts[-1]["tau"]["mean"]
    ax_tau.annotate(
        f"MSP τ: {tau_lo:.3f} @ n={n_lo}\n→ {tau_hi:.3f} @ n={n_hi}\n(Δ={tau_hi-tau_lo:+.3f})",
        xy=(n_hi, tau_hi), xytext=(n_hi - 3.5, tau_hi - 0.12),
        fontsize=8.5, color=METHOD_STYLE["msp"]["color"],
        arrowprops=dict(arrowstyle="->", color=METHOD_STYLE["msp"]["color"], lw=1.2),
    )

    # ── Recall panel formatting ───────────────────────────────────────────────
    ax_rec.set_title(f"OOD Recall vs n_known\n(fraction of unregistered species correctly rejected @ budget={REF_BUDGET})")
    ax_rec.set_xlabel("Registered species (n_known)")
    ax_rec.set_ylabel("OOD recall (↑ better)")
    ax_rec.set_ylim(-0.05, 1.10)
    ax_rec.set_xticks(sorted({p["n_known"] for m in methods for p in sweep[m]}))
    ax_rec.axhline(0.9, ls="--", color="gray", lw=1, alpha=0.6, label="0.9 target")
    ax_rec.axhline(0.7, ls=":",  color="gray", lw=1, alpha=0.4, label="0.7 floor")
    ax_rec.grid(True, alpha=0.3)
    ax_rec.legend(fontsize=10, ncol=2)

    # ── Softmax dilution callout ─────────────────────────────────────────────
    fig.text(
        0.5, 0.01,
        "Softmax dilution: as n_known grows, max(softmax) shrinks even for correct predictions → "
        "τ (MSP/Energy) must drift upward;\nfeature-based scores (kNN/Mahalanobis) are unaffected. "
        "High recall std = sparse OOD folds (few held-out species).",
        ha="center", fontsize=8, color="#555555",
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved -> {OUT_PATH}")

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"\n{'method':<14} {'n_known':>8} {'tau_mean':>10} {'ood_recall':>12}")
    print("-" * 48)
    for m in methods:
        for pt in sorted(sweep[m], key=lambda p: p["n_known"]):
            print(f"{m:<14} {pt['n_known']:>8} {pt['tau']['mean']:>10.4f} "
                  f"{pt['ood_recall']['mean']:>12.4f} ±{pt['ood_recall']['std']:.4f}")
        print()


if __name__ == "__main__":
    main()
