"""Visualize rejection-threshold calibration results.

Reads ONLY threshold_results.json (per the project's "visualize from results
only" rule — never re-reads annotated.json or the dataset). Produces four figures
into <results_dir>/figures/:

  1. frr_recall_vs_budget.png  — per method: realized false-reject rate AND OOD
     recall as the false-reject budget is swept (the operating-curve figure). The
     dashed identity line shows where realized FRR == budget (perfect calibration).
  2. static_vs_dynamic.png     — per method at ref_budget: realized-FRR spread for
     dynamic (recalibrate per fold) vs static (one tau across folds, LOFO). Wide
     static bars => one fixed threshold does not transfer across compositions.
  3. tau_vs_n_known.png        — calibrated tau vs number of registered (KNOWN)
     species per method. Flat => a static threshold survives registration growth;
     sloped (expected for MSP/Energy) => dynamic recalibration needed.
  4. species_recall_at_ref.png — per held-out species OOD recall at ref_budget
     (which unregistered species still slip past the gate).

Usage::

    python scripts/plot_threshold_results.py results/eval_ood_threshold/threshold_results.json
    python scripts/plot_threshold_results.py <json> --out-dir somewhere/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METHODS = ["msp", "energy", "mahalanobis", "knn"]
COLORS = {"msp": "#1f77b4", "energy": "#ff7f0e", "mahalanobis": "#2ca02c", "knn": "#d62728"}


def _load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _budget_keys(cal: dict, budgets: list) -> list:
    """Return (budget_float, key_string) pairs in ascending budget order."""
    out = []
    for b in budgets:
        key = f"{b:.3f}"
        if key in cal:
            out.append((b, key))
    return sorted(out, key=lambda kv: kv[0])


def plot_frr_recall_vs_budget(res: dict, out: Path) -> None:
    cal = res["calibration"]
    budgets = res["config"]["budgets"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m in METHODS:
        if m not in cal:
            continue
        bk = _budget_keys(cal[m], budgets)
        xs = [b for b, _ in bk]
        frr = [cal[m][k]["dynamic"]["realized_frr"]["mean"] for _, k in bk]
        frr_e = [cal[m][k]["dynamic"]["realized_frr"]["std"] for _, k in bk]
        rec = [cal[m][k]["dynamic"]["ood_recall"]["mean"] for _, k in bk]
        rec_e = [cal[m][k]["dynamic"]["ood_recall"]["std"] for _, k in bk]
        axes[0].errorbar(xs, frr, yerr=frr_e, marker="o", capsize=3,
                         color=COLORS[m], label=m)
        axes[1].errorbar(xs, rec, yerr=rec_e, marker="o", capsize=3,
                         color=COLORS[m], label=m)
    lim = max(budgets)
    axes[0].plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6, label="ideal (FRR=budget)")
    axes[0].set_xlabel("false-reject budget")
    axes[0].set_ylabel("realized false-reject rate (on held-out ID)")
    axes[0].set_title("Calibration: realized FRR vs budget")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("false-reject budget")
    axes[1].set_ylabel("OOD recall (unregistered species rejected)")
    axes[1].set_title("Rejection power vs budget")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle("Threshold operating curves (dynamic per-fold calibration)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_static_vs_dynamic(res: dict, out: Path) -> None:
    cal = res["calibration"]
    ref = res["config"]["ref_budget"]
    key = f"{ref:.3f}"
    methods = [m for m in METHODS if m in cal and key in cal[m]]
    x = np.arange(len(methods))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    dyn = [cal[m][key]["dynamic"]["realized_frr"]["mean"] for m in methods]
    dyn_e = [cal[m][key]["dynamic"]["realized_frr"]["std"] for m in methods]
    sta = [cal[m][key]["static_lofo"]["realized_frr"]["mean"] for m in methods]
    sta_e = [cal[m][key]["static_lofo"]["realized_frr"]["std"] for m in methods]
    ax.bar(x - w / 2, dyn, w, yerr=dyn_e, capsize=4, label="dynamic (recal per fold)",
           color="#4c72b0")
    ax.bar(x + w / 2, sta, w, yerr=sta_e, capsize=4, label="static (LOFO transfer)",
           color="#dd8452")
    ax.axhline(ref, color="k", ls="--", lw=1, alpha=0.7, label=f"budget = {ref:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("realized false-reject rate")
    ax.set_title(f"Static vs dynamic threshold at budget={ref:.2f}\n"
                 "(error bar = spread across folds; wide static bar = poor transfer)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_tau_vs_n_known(res: dict, out: Path) -> None:
    sweep = res.get("n_known_sweep", {})
    if not any(sweep.get(m) for m in METHODS):
        return
    ref = res["config"]["ref_budget"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m in METHODS:
        pts = sweep.get(m, [])
        if not pts:
            continue
        pts = sorted(pts, key=lambda p: p["n_known"])
        nk = [p["n_known"] for p in pts]
        tau = [p["tau"]["mean"] for p in pts]
        tau_e = [p["tau"]["std"] for p in pts]
        rec = [p["ood_recall"]["mean"] for p in pts]
        rec_e = [p["ood_recall"]["std"] for p in pts]
        axes[0].errorbar(nk, tau, yerr=tau_e, marker="o", capsize=3,
                         color=COLORS[m], label=m)
        axes[1].errorbar(nk, rec, yerr=rec_e, marker="o", capsize=3,
                         color=COLORS[m], label=m)
    axes[0].set_xlabel("number of registered (KNOWN) species")
    axes[0].set_ylabel(f"calibrated tau (budget={ref:.2f})")
    axes[0].set_title("Threshold stability vs registered-species count\n"
                      "(flat => static OK; sloped => needs dynamic recal)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("number of registered (KNOWN) species")
    axes[1].set_ylabel("OOD recall at fixed budget")
    axes[1].set_title("Rejection power vs registered-species count")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_species_recall_at_ref(res: dict, out: Path) -> None:
    per_sp = res.get("per_species_ood_recall_at_ref", {})
    ref = res["config"]["ref_budget"]
    # Order species by mean recall across methods (hardest-to-reject first).
    species = sorted(
        {sp for m in per_sp for sp in per_sp[m]},
        key=lambda sp: np.mean([
            per_sp[m][sp]["mean"] for m in per_sp
            if sp in per_sp[m] and per_sp[m][sp]["mean"] is not None
        ]) if any(sp in per_sp[m] for m in per_sp) else 1.0,
    )
    if not species:
        return
    methods = [m for m in METHODS if m in per_sp]
    x = np.arange(len(species))
    w = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(species)), 5))
    for j, m in enumerate(methods):
        vals = [
            (per_sp[m][sp]["mean"] if sp in per_sp[m] and per_sp[m][sp]["mean"] is not None else 0.0)
            for sp in species
        ]
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, vals, w, color=COLORS[m], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(species, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("OOD recall (fraction rejected)")
    ax.set_title(f"Per-species rejection rate at budget={ref:.2f}\n"
                 "(low bar = unregistered species that slips through)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_json", type=str, help="path to threshold_results.json")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="figure output dir (default: <results_dir>/figures)")
    args = ap.parse_args()

    path = Path(args.results_json)
    res = _load(path)
    out_dir = Path(args.out_dir) if args.out_dir else path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_frr_recall_vs_budget(res, out_dir / "frr_recall_vs_budget.png")
    plot_static_vs_dynamic(res, out_dir / "static_vs_dynamic.png")
    plot_tau_vs_n_known(res, out_dir / "tau_vs_n_known.png")
    plot_species_recall_at_ref(res, out_dir / "species_recall_at_ref.png")
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
