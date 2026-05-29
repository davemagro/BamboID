#!/usr/bin/env python3
"""
plot_phase1_winner.py — Visualize the Phase 1 Steps B/C/D sweeps produced by
``scripts/run_phase1_with_winner.sh``. Generates a separate set of figures
for each (backbone, classifier) pair listed in CANDIDATES.

Run from the bamboo-fsl project root:
    python scripts/plot_phase1_winner.py

Edit CANDIDATES below if you swept different pairs.

Outputs (under ``results/figures/``):
    phase1_{backbone}_{tag}_kshot_curve.png
    phase1_{backbone}_{tag}_nway_curve.png
    phase1_{backbone}_{tag}_query_agg.png
    phase1_{backbone}_{tag}_summary.{csv,md}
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


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

# ── Candidates — one set of figures per entry ────────────────────────────────
# (backbone_key, classifier_tag, display_label, primary_colour, secondary_colour)
# backbone_key + classifier_tag MUST match the PREFIX used by
# run_phase1_with_winner.sh: f"eval_p1_{backbone}_{tag}"
CANDIDATES = [
    ("dino_vits",       "lp", "DINO ViT-S/16 LP",   "#1976D2", "#90CAF9"),
    ("efficientnet_b0", "lp", "EfficientNet-B0 LP", "#E65100", "#FFCC80"),
]

# Sweep grids — must match the values run by the shell script
K_SHOTS  = [1, 3, 5, 10, 20]
N_WAYS   = [3, 5, 10, 13]
N_QUERIES = [1, 3, 5, 10]
NONAGG_QUERIES = [3, 5, 10]  # q=1 omitted in non-agg (identical to agg)

PCT = plt.FuncFormatter(lambda v, _: f"{v:.0f}%")

RC = {
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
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


# ── Loading helpers ──────────────────────────────────────────────────────────
def prefix(backbone: str, tag: str) -> str:
    return f"eval_p1_{backbone}_{tag}"


def load(name: str) -> Optional[dict]:
    p = RESULTS_DIR / name / "eval_results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def pct(v):
    if isinstance(v, (list, tuple)):
        return [x * 100 for x in v]
    return v * 100


def err_lohi(rs: list[Optional[dict]]) -> tuple[list[float], list[float]]:
    lo, hi = [], []
    for r in rs:
        if r is None:
            lo.append(0.0); hi.append(0.0)
        else:
            lo.append(pct(r["accuracy_mean"] - r["accuracy_ci_lo"]))
            hi.append(pct(r["accuracy_ci_hi"] - r["accuracy_mean"]))
    return lo, hi


def means(rs: list[Optional[dict]]) -> list[float]:
    return [float("nan") if r is None else pct(r["accuracy_mean"]) for r in rs]


def save_fig(fig, name: str) -> None:
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def _drop_nan(xs, ys, elo, ehi):
    out_x, out_y, out_lo, out_hi = [], [], [], []
    for x, y, lo, hi in zip(xs, ys, elo, ehi):
        if not np.isnan(y):
            out_x.append(x); out_y.append(y)
            out_lo.append(lo); out_hi.append(hi)
    return out_x, out_y, out_lo, out_hi


# ── Per-candidate plots ──────────────────────────────────────────────────────
def plot_kshot(backbone, tag, label, color, present_runs):
    pref = prefix(backbone, tag)
    names = [f"{pref}_13w{k}s5q_agg" for k in K_SHOTS]
    rs = [load(n) for n in names]
    present_runs.extend(n for n, r in zip(names, rs) if r is not None)

    ys = means(rs); elo, ehi = err_lohi(rs)
    xs, ys, elo, ehi = _drop_nan(K_SHOTS, ys, elo, ehi)
    if not xs:
        print(f"  [skip] k-shot — no data for {label}"); return

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.errorbar(xs, ys, yerr=[elo, ehi],
                    color=color, marker="o", linewidth=2.2,
                    markersize=8, capsize=4, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}%", (x, y),
                        textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9, color=color)
        ax.set_xscale("log")
        ax.set_xticks(K_SHOTS)
        ax.set_xticklabels([str(k) for k in K_SHOTS])
        ax.set_xlabel("k (gallery shots per species)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Sweep B — Accuracy vs Gallery Size\n"
                     f"{label}  (13-way, 5-query aggregated, 600 episodes)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_fig(fig, f"phase1_{backbone}_{tag}_kshot_curve.png")


def plot_nway(backbone, tag, label, color, present_runs):
    pref = prefix(backbone, tag)
    names = [f"{pref}_{n}w10s5q_agg" for n in N_WAYS]
    rs = [load(n) for n in names]
    present_runs.extend(n for n, r in zip(names, rs) if r is not None)

    ys = means(rs); elo, ehi = err_lohi(rs)
    xs, ys, elo, ehi = _drop_nan(N_WAYS, ys, elo, ehi)
    if not xs:
        print(f"  [skip] n-way — no data for {label}"); return

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.errorbar(xs, ys, yerr=[elo, ehi],
                    color=color, marker="o", linewidth=2.2,
                    markersize=8, capsize=4, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}%", (x, y),
                        textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9, color=color)
        ax.set_xticks(N_WAYS)
        ax.set_xticklabels([f"{n}-way" for n in N_WAYS])
        ax.set_xlabel("Number of species (n-way)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Sweep C — Accuracy vs Class Count\n"
                     f"{label}  (k=10 shots, 5-query aggregated, 600 episodes)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower left")
        fig.tight_layout()
        save_fig(fig, f"phase1_{backbone}_{tag}_nway_curve.png")


def plot_query_agg(backbone, tag, label, color_solid, color_dashed, present_runs):
    pref = prefix(backbone, tag)

    agg_names = [f"{pref}_13w10s{q}q_agg" for q in N_QUERIES]
    agg_rs    = [load(n) for n in agg_names]
    present_runs.extend(n for n, r in zip(agg_names, agg_rs) if r is not None)
    agg_y = means(agg_rs); agg_lo, agg_hi = err_lohi(agg_rs)
    ax_x, ax_y, ax_lo, ax_hi = _drop_nan(N_QUERIES, agg_y, agg_lo, agg_hi)

    non_names = [f"{pref}_13w10s{q}q" for q in NONAGG_QUERIES]
    non_rs    = [load(n) for n in non_names]
    present_runs.extend(n for n, r in zip(non_names, non_rs) if r is not None)
    non_y = means(non_rs); non_lo, non_hi = err_lohi(non_rs)
    nx, ny, nlo, nhi = _drop_nan(NONAGG_QUERIES, non_y, non_lo, non_hi)

    if not ax_x and not nx:
        print(f"  [skip] query × agg — no data for {label}"); return

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        if ax_x:
            ax.errorbar(ax_x, ax_y, yerr=[ax_lo, ax_hi],
                        color=color_solid, marker="o", linewidth=2.2,
                        markersize=8, capsize=4,
                        label="Aggregated", linestyle="-")
            for x, y in zip(ax_x, ax_y):
                ax.annotate(f"{y:.1f}%", (x, y),
                            textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=8.5, color=color_solid)
        if nx:
            ax.errorbar(nx, ny, yerr=[nlo, nhi],
                        color=color_solid, marker="s", linewidth=1.8,
                        markersize=7, capsize=4, alpha=0.6,
                        label="Per-image", linestyle="--")
            for x, y in zip(nx, ny):
                ax.annotate(f"{y:.1f}%", (x, y),
                            textcoords="offset points", xytext=(0, -14),
                            ha="center", fontsize=8.5, color=color_solid, alpha=0.8)

        ax.set_xticks(N_QUERIES)
        ax.set_xlabel("Query images per prediction")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Sweep D — Query Count × Aggregation\n"
                     f"{label}  (13-way, k=10 shots, 600 episodes)")
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save_fig(fig, f"phase1_{backbone}_{tag}_query_agg.png")


# ── Per-candidate summary table ──────────────────────────────────────────────
def write_summary(backbone, tag, label, present_runs):
    seen, rows = set(), []
    for name in present_runs:
        if name in seen: continue
        seen.add(name)
        r = load(name)
        if r is None: continue
        per_ep = r.get("per_episode_acc", [])
        std = float(np.std(per_ep)) * 100 if per_ep else float("nan")
        rows.append({
            "experiment": name,
            "n_way":      r.get("n_way", ""),
            "k_shot":     r.get("k_shot", ""),
            "n_query":    r.get("n_query", ""),
            "agg":        r.get("aggregate_query", ""),
            "accuracy":   pct(r["accuracy_mean"]),
            "ci_lo":      pct(r["accuracy_ci_lo"]),
            "ci_hi":      pct(r["accuracy_ci_hi"]),
            "std":        std,
            "elapsed_s":  r.get("elapsed_s", float("nan")),
        })
    if not rows:
        print(f"  [skip] summary — no data for {label}"); return
    rows.sort(key=lambda d: (d["n_way"], d["k_shot"], d["n_query"],
                             -int(bool(d["agg"]))))

    csv_path = FIGURES_DIR / f"phase1_{backbone}_{tag}_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"  -> {csv_path}")

    md_path = FIGURES_DIR / f"phase1_{backbone}_{tag}_summary.md"
    lines = [
        f"# Phase 1 Winner Sweeps — {label}",
        "",
        "Sorted by (n_way, k_shot, n_query, agg).",
        "",
        "| Experiment | n-way | k-shot | n-query | Agg | Accuracy | 95% CI | std | Time (s) |",
        "|:---|---:|---:|---:|:---:|---:|:---|---:|---:|",
    ]
    for r in rows:
        ci = f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
        agg = "✓" if r["agg"] else " "
        lines.append(
            f"| `{r['experiment']}` | {r['n_way']} | {r['k_shot']} | {r['n_query']} "
            f"| {agg} | **{r['accuracy']:.2f}%** | {ci} | {r['std']:.2f} | {r['elapsed_s']:.0f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> {md_path}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {FIGURES_DIR}/\n")
    any_data = False
    for backbone, tag, label, c_solid, c_dashed in CANDIDATES:
        print(f"=== {label}  ({backbone}, {tag}) ===")
        present_runs: list[str] = []
        plot_kshot(backbone, tag, label, c_solid, present_runs)
        plot_nway(backbone, tag, label, c_solid, present_runs)
        plot_query_agg(backbone, tag, label, c_solid, c_dashed, present_runs)
        write_summary(backbone, tag, label, present_runs)
        if present_runs:
            any_data = True
        print()

    if not any_data:
        print("No results found. Did run_phase1_with_winner.sh finish?")
        print("Expected name prefix: eval_p1_{backbone}_{tag}_*")
    print("Done.")


if __name__ == "__main__":
    main()
