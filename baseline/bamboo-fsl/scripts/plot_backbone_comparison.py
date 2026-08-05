#!/usr/bin/env python3
"""
plot_backbone_comparison.py -- Backbone x classifier accuracy analysis + RPi latency.

Reads:
  results/eval_backbone_{key}_{variant}_13w10s5q_agg/eval_results.json  (6 backbones x 3)
  results/rpi_backbone_classifier_bench.json                             (RPi latency)

Outputs (under results/figures/):
  backbone_grouped_bars.png         -- 6 backbones x 3 variants, 95% CIs
  backbone_ranked.png               -- all 18 runs ranked
  backbone_episode_distribution.png -- per-episode boxplots
  rpi_latency.png                   -- RPi backbone latency bar chart
  accuracy_vs_latency.png           -- accuracy-latency tradeoff scatter
  backbone_summary.csv / .md        -- flat tables

Run from bamboo-fsl project root:
    python scripts/plot_backbone_comparison.py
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
RPI_BENCH   = RESULTS_DIR / "rpi_backbone_classifier_bench.json"

# ── Backbones (ordered CNN → ViT, oldest → newest) ───────────────────────────
# (key-in-exp-name, display label, family, feat_dim)
BACKBONES = [
    ("resnet50",        "ResNet-50",         "CNN",      2048),
    ("efficientnet_b0", "EfficientNet-B0",   "CNN",      1280),
    ("mobilenet_v3",    "MobileNet-V3-L",    "CNN",       960),
    ("dinov3_vits",     "DINOv3 ViT-S+/16",  "SSL ViT",  384),
]

# Mapping from bench JSON keys to BACKBONES keys
_BENCH_KEY_MAP = {
    "resnet50":           "resnet50",
    "efficientnet_b0":    "efficientnet_b0",
    "mobilenet_v3_large": "mobilenet_v3",
    "dinov3_vits16":      "dinov3_vits",
}

VARIANTS = [
    ("ss",       "SimpleShot (centered)",     "#1976D2"),
    ("ss_noctr", "SimpleShot (no centering)", "#42A5F5"),
    ("lp",       "LinearProbe",               "#E65100"),
]

SUFFIX = "13w10s5q_agg"

FAMILY_COLOR = {
    "CNN":     "#78909C",
    "SSL ViT": "#2E7D32",
}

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
    "xtick.labelsize":   9,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       150,
}


# ── Loaders ───────────────────────────────────────────────────────────────────

def exp_name(backbone_key: str, variant_key: str) -> str:
    return f"eval_backbone_{backbone_key}_{variant_key}_{SUFFIX}"


def load_result(name: str) -> Optional[dict]:
    p = RESULTS_DIR / name / "eval_results.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_bench() -> Optional[dict]:
    if not RPI_BENCH.exists():
        return None
    raw = json.loads(RPI_BENCH.read_text())
    # Re-key using the BACKBONES key convention
    return {_BENCH_KEY_MAP.get(k, k): v for k, v in raw["results"].items()}


def pct(v):
    if isinstance(v, (list, tuple)):
        return [x * 100 for x in v]
    return v * 100


def err_lohi(r: dict) -> tuple[float, float]:
    return (
        pct(r["accuracy_mean"] - r["accuracy_ci_lo"]),
        pct(r["accuracy_ci_hi"] - r["accuracy_mean"]),
    )


def gather() -> dict[tuple[str, str], dict]:
    data: dict[tuple[str, str], dict] = {}
    missing: list[str] = []
    for bkey, _, _, _ in BACKBONES:
        for vkey, _, _ in VARIANTS:
            name = exp_name(bkey, vkey)
            r = load_result(name)
            if r is None:
                missing.append(name)
            else:
                data[(bkey, vkey)] = r
    if missing:
        print(f"  [warn] {len(missing)} run(s) missing:")
        for n in missing:
            print(f"         - {n}")
    return data


def save_fig(fig, name: str) -> None:
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


# ── Plot 1: grouped bar chart ─────────────────────────────────────────────────

def plot_grouped_bars(data: dict) -> None:
    print("Plot 1: grouped bars (backbone x variant)")
    n_b = len(BACKBONES)
    n_v = len(VARIANTS)
    x = np.arange(n_b)
    w = 0.78 / n_v

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(13, 6))

        all_means = []
        for vi, (vkey, vlabel, vcolor) in enumerate(VARIANTS):
            means, errs_lo, errs_hi = [], [], []
            for bkey, _, _, _ in BACKBONES:
                r = data.get((bkey, vkey))
                if r is None:
                    means.append(np.nan); errs_lo.append(0.0); errs_hi.append(0.0)
                else:
                    means.append(pct(r["accuracy_mean"]))
                    lo, hi = err_lohi(r)
                    errs_lo.append(lo); errs_hi.append(hi)
            all_means.extend([m for m in means if not np.isnan(m)])
            offset = (vi - (n_v - 1) / 2) * w
            ax.bar(x + offset, means, w, color=vcolor, alpha=0.88, label=vlabel,
                   yerr=[errs_lo, errs_hi], capsize=3,
                   error_kw={"elinewidth": 1.0, "ecolor": "#555555"})
            for xi, m in zip(x + offset, means):
                if not np.isnan(m):
                    ax.text(xi, m + 0.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5)

        # Shade CNN vs ViT groups (CNN: indices 0-2, ViT: index 3)
        ax.axvspan(-0.5, 2.5, alpha=0.04, color="#607D8B", zorder=0)
        ax.axvspan(2.5,  3.5, alpha=0.04, color="#388E3C", zorder=0)

        # Highlight overall winner
        best_b_idx, best_mean = -1, -1.0
        for bi, (bkey, _, _, _) in enumerate(BACKBONES):
            for vkey, _, _ in VARIANTS:
                r = data.get((bkey, vkey))
                if r and pct(r["accuracy_mean"]) > best_mean:
                    best_mean = pct(r["accuracy_mean"]); best_b_idx = bi
        if best_b_idx >= 0:
            ax.axvspan(best_b_idx - 0.5, best_b_idx + 0.5,
                       alpha=0.10, color="#4CAF50", zorder=0)

        ax.set_xticks(x)
        ax.set_xticklabels([b[1] for b in BACKBONES])
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Backbone x Classifier Selection\n"
                     "13-way 10-shot 5-query aggregated, eval_split=all, 600 episodes")
        if all_means:
            ax.set_ylim(max(0, min(all_means) - 5), min(100, max(all_means) + 6))
        ax.yaxis.set_major_formatter(PCT)
        ax.legend(loc="lower right", framealpha=0.95)
        fig.tight_layout(pad=0.8)
        save_fig(fig, "backbone_grouped_bars.png")


# ── Plot 2: ranked horizontal bars ───────────────────────────────────────────

def plot_ranked(data: dict) -> None:
    print("Plot 2: ranked horizontal bars")
    color_for_variant  = {v[0]: v[2] for v in VARIANTS}
    label_for_variant  = {v[0]: v[1] for v in VARIANTS}
    label_for_backbone = {b[0]: b[1] for b in BACKBONES}

    rows = []
    for (bkey, vkey), r in data.items():
        rows.append({
            "label":  f"{label_for_backbone[bkey]} + {label_for_variant[vkey]}",
            "mean":   pct(r["accuracy_mean"]),
            "ci":     err_lohi(r),
            "color":  color_for_variant[vkey],
        })
    if not rows:
        print("  No data -- skipping"); return
    rows.sort(key=lambda d: d["mean"])

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(11, max(4, 0.4 * len(rows) + 1.5)))
        y = np.arange(len(rows))
        means   = [d["mean"]    for d in rows]
        errs_lo = [d["ci"][0]   for d in rows]
        errs_hi = [d["ci"][1]   for d in rows]
        colors  = [d["color"]   for d in rows]

        ax.barh(y, means, color=colors, alpha=0.88,
                xerr=[errs_lo, errs_hi], capsize=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#555555"})
        for yi, m in zip(y, means):
            ax.text(m + 0.3, yi, f"{m:.2f}%", va="center", fontsize=8.5)
        # Highlight winner
        ax.barh(y[-1], means[-1], color=colors[-1], alpha=1.0,
                edgecolor="#2E7D32", linewidth=2.5)

        ax.set_yticks(y)
        ax.set_yticklabels([d["label"] for d in rows], fontsize=8.5)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("All Runs Ranked -- Winner Highlighted")
        ax.xaxis.set_major_formatter(PCT)
        ax.set_xlim(max(0, min(means) - 5), min(100, max(means) + 6))
        ax.grid(True, axis="x", color="#DDDDDD"); ax.grid(False, axis="y")
        ax.legend(handles=[mpatches.Patch(color=v[2], label=v[1]) for v in VARIANTS],
                  loc="lower right")
        fig.tight_layout()
        save_fig(fig, "backbone_ranked.png")


# ── Plot 3: per-episode distribution ─────────────────────────────────────────

def plot_episode_distribution(data: dict) -> None:
    print("Plot 3: per-episode accuracy distribution")
    label_for_backbone = {b[0]: b[1] for b in BACKBONES}
    color_for_variant  = {v[0]: v[2] for v in VARIANTS}

    entries = []
    for (bkey, vkey), r in data.items():
        if "per_episode_acc" not in r:
            continue
        entries.append({
            "label": f"{label_for_backbone[bkey]}\n{vkey.upper().replace('_','-')}",
            "dist":  [pct(v) for v in r["per_episode_acc"]],
            "mean":  pct(r["accuracy_mean"]),
            "color": color_for_variant[vkey],
        })
    if not entries:
        print("  No per_episode_acc -- skipping"); return
    entries.sort(key=lambda d: d["mean"])

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(max(12, 0.7 * len(entries) + 2), 6))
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
            patch.set_facecolor(e["color"]); patch.set_alpha(0.75)

        ax.set_ylabel("Episode Accuracy (%)")
        ax.set_title("Per-Episode Accuracy Distribution (600 episodes, sorted by mean)")
        ax.yaxis.set_major_formatter(PCT)
        ax.tick_params(axis="x", labelrotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.legend(handles=[mpatches.Patch(color=v[2], alpha=0.75, label=v[1])
                           for v in VARIANTS], loc="lower right")
        fig.tight_layout()
        save_fig(fig, "backbone_episode_distribution.png")


# ── Plot 4: RPi latency bar chart ─────────────────────────────────────────────

def plot_rpi_latency(bench: dict) -> None:
    print("Plot 4: RPi backbone latency")
    label_for_backbone  = {b[0]: b[1] for b in BACKBONES}
    family_for_backbone = {b[0]: b[2] for b in BACKBONES}

    bb_keys = [b[0] for b in BACKBONES if b[0] in bench]
    if not bb_keys:
        print("  No bench data -- skipping"); return

    labels  = [label_for_backbone[k] for k in bb_keys]
    medians = [bench[k]["backbone"]["median_ms"] for k in bb_keys]
    p95s    = [bench[k]["backbone"]["p95_ms"]    for k in bb_keys]
    colors  = [FAMILY_COLOR[family_for_backbone[k]] for k in bb_keys]
    errs_hi = [p - m for p, m in zip(p95s, medians)]

    missing = [b[1] for b in BACKBONES if b[0] not in bench]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(bb_keys))
        ax.bar(x, medians, color=colors, alpha=0.88, width=0.5,
               yerr=[np.zeros(len(errs_hi)), errs_hi],
               capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#555"})

        for xi, m, p in zip(x, medians, p95s):
            ax.text(xi, p + 4, f"{m:.0f} ms", ha="center", va="bottom",
                    fontsize=11, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Backbone forward pass (ms)")
        ax.set_title("RPi 5 Backbone Inference Latency\n"
                     "13-way 10-shot, 4 threads, 30 iterations (median + p95)")
        ax.set_ylim(0, max(p95s) * 1.30)
        ax.grid(True, axis="y"); ax.grid(False, axis="x")

        legend_handles = [mpatches.Patch(color=c, label=fam)
                          for fam, c in FAMILY_COLOR.items()]
        ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9)

        # Classifier overhead + budget note as footer
        clf_max = max(
            bench[k]["classifiers"].get("lp", {}).get("median_ms", 0)
            for k in bb_keys
        )
        notes = [f"Classifier overhead: <{clf_max:.1f} ms (negligible)",
                 "2 s hard budget -- all shown backbones pass by >7x"]
        if missing:
            notes.append(f"Not benchmarked: {', '.join(missing)}")
        ax.text(0.01, -0.14, "  |  ".join(notes),
                transform=ax.transAxes, fontsize=7.5, color="#666",
                style="italic", va="top")

        fig.subplots_adjust(bottom=0.18)
        save_fig(fig, "rpi_latency.png")


# ── Plot 5: Accuracy vs RPi latency scatter ───────────────────────────────────

def plot_accuracy_vs_latency(data: dict, bench: dict) -> None:
    print("Plot 5: accuracy vs RPi latency scatter")

    label_for_backbone  = {b[0]: b[1] for b in BACKBONES}
    family_for_backbone = {b[0]: b[2] for b in BACKBONES}
    params_for_backbone = {}
    for bkey, _, _, _ in BACKBONES:
        if bkey in bench:
            params_for_backbone[bkey] = bench[bkey]["n_params"]

    # LP accuracy for each backbone that has both accuracy + latency data
    points = []
    for bkey in bench:
        r = data.get((bkey, "lp"))
        if r is None:
            continue
        latency = bench[bkey]["backbone"]["median_ms"]
        accuracy = pct(r["accuracy_mean"])
        ci_lo, ci_hi = err_lohi(r)
        n_params = bench[bkey]["n_params"]
        points.append({
            "key":      bkey,
            "label":    label_for_backbone.get(bkey, bkey),
            "family":   family_for_backbone.get(bkey, "CNN"),
            "latency":  latency,
            "accuracy": accuracy,
            "ci_lo":    ci_lo,
            "ci_hi":    ci_hi,
            "n_params": n_params,
        })

    if len(points) < 2:
        print("  Not enough data points -- skipping"); return

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 6))

        # Bubble size proportional to sqrt(params) for legibility
        max_params = max(p["n_params"] for p in points)
        for pt in points:
            size = 200 * (pt["n_params"] / max_params) ** 0.5 + 80
            color = FAMILY_COLOR[pt["family"]]
            ax.scatter(pt["latency"], pt["accuracy"],
                       s=size, color=color, alpha=0.85, zorder=3,
                       edgecolors="white", linewidths=1.5)
            ax.errorbar(pt["latency"], pt["accuracy"],
                        yerr=[[pt["ci_lo"]], [pt["ci_hi"]]],
                        fmt="none", ecolor=color, elinewidth=1.2,
                        capsize=3, zorder=2)
            # Label offset to avoid overlap
            offset_x = 6 if pt["latency"] < 200 else -6
            ha = "left" if pt["latency"] < 200 else "right"
            ax.annotate(
                f"{pt['label']}\n{pt['accuracy']:.1f}%  {pt['latency']:.0f} ms",
                (pt["latency"], pt["accuracy"]),
                xytext=(offset_x, 8), textcoords="offset points",
                fontsize=8.5, ha=ha,
                arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.8),
            )

        # Budget line
        ax.axvline(2000, color="#C62828", linewidth=1.0, linestyle="--", alpha=0.7)
        ax.text(2020, ax.get_ylim()[0] + 0.3, "2 s budget",
                color="#C62828", fontsize=8.5, rotation=90, va="bottom")

        # Ideal region shading (fast + accurate)
        best_acc = max(pt["accuracy"] for pt in points)
        ax.axhline(best_acc, color="#4CAF50", linewidth=0.8,
                   linestyle=":", alpha=0.6)

        ax.set_xlabel("RPi 5 backbone latency (ms)")
        ax.set_ylabel("LinearProbe accuracy (%)")
        ax.set_title("Accuracy vs RPi Latency -- LinearProbe\n"
                     "(bubble size = parameter count)")
        ax.yaxis.set_major_formatter(PCT)
        ax.grid(True, color="#DDDDDD")

        legend_handles = [mpatches.Patch(color=c, label=fam)
                          for fam, c in FAMILY_COLOR.items()]
        # Bubble size legend
        for params_label, frac in [("3 M", 0.13), ("24 M", 1.0)]:
            s = 200 * frac ** 0.5 + 80
            legend_handles.append(
                plt.scatter([], [], s=s, color="#999", alpha=0.6,
                            label=f"{params_label} params")
            )
        ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)

        fig.tight_layout()
        save_fig(fig, "accuracy_vs_latency.png")


# ── Summary table ─────────────────────────────────────────────────────────────

def write_summary(data: dict, bench: Optional[dict]) -> None:
    print("Summary table")
    label_for_backbone   = {b[0]: b[1] for b in BACKBONES}
    feat_dim_for_backbone= {b[0]: b[3] for b in BACKBONES}
    label_for_variant    = {v[0]: v[1] for v in VARIANTS}

    rows = []
    for (bkey, vkey), r in data.items():
        per_ep = r.get("per_episode_acc", [])
        std = float(np.std(per_ep)) * 100 if per_ep else float("nan")
        rpi_ms = float("nan")
        if bench and bkey in bench:
            rpi_ms = bench[bkey]["backbone"]["median_ms"]
        rows.append({
            "backbone":   label_for_backbone[bkey],
            "feat_dim":   feat_dim_for_backbone[bkey],
            "classifier": label_for_variant[vkey],
            "accuracy":   pct(r["accuracy_mean"]),
            "ci_lo":      pct(r["accuracy_ci_lo"]),
            "ci_hi":      pct(r["accuracy_ci_hi"]),
            "std":        std,
            "rpi_ms":     rpi_ms,
            "elapsed_s":  r.get("elapsed_s", float("nan")),
            "experiment": r.get("experiment_name", ""),
        })
    rows.sort(key=lambda d: -d["accuracy"])

    csv_path = FIGURES_DIR / "backbone_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  -> {csv_path}")

    md_path = FIGURES_DIR / "backbone_summary.md"
    lines = [
        "# Backbone Comparison Summary",
        "",
        "Setting: 13-way 10-shot 5-query aggregated, eval_split=all, 600 episodes.",
        "RPi latency = backbone forward pass median (ms) on Raspberry Pi 5, 4 threads.",
        "Sorted by accuracy (descending).",
        "",
        "| Rank | Backbone | Dim | Classifier | Accuracy | 95% CI | Std | RPi ms |",
        "|---:|:---|---:|:---|---:|:---|---:|---:|",
    ]
    for i, r in enumerate(rows, start=1):
        ci   = f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
        rpi  = f"{r['rpi_ms']:.0f}" if not np.isnan(r["rpi_ms"]) else "—"
        lines.append(
            f"| {i} | {r['backbone']} | {r['feat_dim']} | {r['classifier']} "
            f"| **{r['accuracy']:.2f}%** | {ci} | {r['std']:.2f} | {rpi} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> {md_path}")

    if rows:
        w = rows[0]
        print(f"\n  Winner: {w['backbone']} + {w['classifier']} "
              f"-> {w['accuracy']:.2f}% [{w['ci_lo']:.2f}, {w['ci_hi']:.2f}]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {FIGURES_DIR}/\n")

    data  = gather()
    bench = load_bench()

    if not data:
        print("\nNo accuracy results found.")
        return
    if bench:
        print(f"  RPi bench loaded: {list(bench.keys())}")
    else:
        print("  [warn] RPi bench not found — latency plots will be skipped")
    print()

    plot_grouped_bars(data)
    plot_ranked(data)
    plot_episode_distribution(data)

    if bench:
        plot_rpi_latency(bench)
        plot_accuracy_vs_latency(data, bench)

    print()
    write_summary(data, bench)
    print("\nDone.")


if __name__ == "__main__":
    main()
