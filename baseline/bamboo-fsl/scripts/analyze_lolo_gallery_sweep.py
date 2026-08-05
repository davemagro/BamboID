"""Visualize gallery coverage sweep results — three gap types.

Reads ``results/lolo_gallery_sweep_results.json`` produced by
``eval_lolo_gallery_sweep.py`` and generates:

  gallery_sweep_quantity.png       — accuracy vs. k (quantity gap)
  gallery_sweep_part_diversity.png — accuracy by gallery strategy (view gap)
  gallery_sweep_location_diversity.png — accuracy vs. n_gallery_locs (location gap)
  gallery_sweep.html               — interactive 3-panel Plotly figure

Usage::

    python scripts/analyze_lolo_gallery_sweep.py
    python scripts/analyze_lolo_gallery_sweep.py \\
        --results path/to/lolo_gallery_sweep_results.json \\
        --deployment-target 0.90 \\
        --output-dir results/figures/lolo_gallery_sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/headless runs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# ---------------------------------------------------------------------------
# Plot 1 — Quantity gap
# ---------------------------------------------------------------------------

def plot_quantity(data: dict, out_dir: Path, deployment_target: float) -> None:
    qs = data.get("quantity_sweep", {})
    per_k = qs.get("per_k", {})
    if not per_k:
        print("No quantity_sweep data found — skipping plot 1.")
        return

    k_values = sorted(int(k) for k in per_k)
    means = [per_k[str(k)]["mean_accuracy"] for k in k_values]
    stds = [per_k[str(k)]["std_accuracy"] for k in k_values]

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = list(range(len(k_values)))

    ax.plot(xs, [m * 100 for m in means], "o-", color="#1976D2", lw=2.5, ms=8,
            label="Mean accuracy (over folds)")
    ax.fill_between(
        xs,
        [(m - s) * 100 for m, s in zip(means, stds)],
        [(m + s) * 100 for m, s in zip(means, stds)],
        alpha=0.18, color="#1976D2", label="±1 std (over folds)",
    )

    for x, m in zip(xs, means):
        ax.annotate(
            f"{m*100:.1f}%", (x, m * 100),
            textcoords="offset points", xytext=(0, 9),
            ha="center", fontsize=8, color="#1976D2",
        )

    ax.axhline(
        deployment_target * 100, ls="--", color="#E53935", lw=1.5,
        label=f"Target ({deployment_target*100:.0f}%)",
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.set_xlabel("Gallery images registered per species (k)", fontsize=11)
    ax.set_ylabel("LOLO Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(
        "Gallery Coverage Effect on LOLO Accuracy\n"
        "(DINOv3 ViT-S+/16 LP, n_query=10, 3 gallery seeds)",
        fontsize=12,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = out_dir / "gallery_sweep_quantity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Plot 2 — Part / view diversity gap
# ---------------------------------------------------------------------------

def plot_part_diversity(data: dict, out_dir: Path) -> None:
    pd_block = data.get("part_diversity", {})
    per_strategy = pd_block.get("per_strategy", {})
    if not per_strategy:
        print("No part_diversity data found — skipping plot 2.")
        return

    k_budget = pd_block.get("k_budget", "?")

    # Order: part_balanced first, then random_k, then *_only sorted by accuracy descending.
    only_entries = sorted(
        [(s, v["mean_accuracy"]) for s, v in per_strategy.items()
         if s not in ("part_balanced", "random_k")],
        key=lambda x: x[1], reverse=True,
    )
    order = ["part_balanced", "random_k"] + [s for s, _ in only_entries]

    labels, values, stds, colors = [], [], [], []
    for s in order:
        if s not in per_strategy:
            continue
        # Human-readable label
        lbl = (
            s.replace("internode_cluster_only", "internode only")
             .replace("_only", " only")
             .replace("_", " ")
             .replace("part balanced", "part-balanced\n(all 4 parts)")
             .replace("random k", "random-k\n(no constraint)")
        )
        labels.append(lbl)
        values.append(per_strategy[s]["mean_accuracy"] * 100)
        stds.append(per_strategy[s]["std_accuracy"] * 100)
        if s == "part_balanced":
            colors.append("#2E7D32")
        elif s == "random_k":
            colors.append("#616161")
        else:
            colors.append("#E65100")

    fig, ax = plt.subplots(figsize=(9, max(4, len(labels) * 0.7 + 1.5)))
    ys = list(range(len(labels)))
    bars = ax.barh(ys, values, xerr=stds, color=colors, alpha=0.85,
                   height=0.55, capsize=4, error_kw={"elinewidth": 1.5})

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Mean LOLO Accuracy (%)", fontsize=11)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(
        f"Gallery View Diversity Effect on LOLO Accuracy\n"
        f"(k={k_budget}, DINOv3 ViT-S+/16 LP, n_query=10)",
        fontsize=12,
    )
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=8, color="#333333",
        )

    # Diversity gap annotation (part_balanced vs. worst *_only)
    if only_entries and "part_balanced" in per_strategy:
        best_acc = per_strategy["part_balanced"]["mean_accuracy"] * 100
        worst_acc = min(v for _, v in only_entries) * 100
        gap = best_acc - worst_acc
        ax.annotate(
            f"View diversity gap: {gap:.1f}%",
            xy=(worst_acc + gap / 2, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -35), textcoords="offset points",
            ha="center", fontsize=9, color="#B71C1C",
            arrowprops=None,
        )

    plt.tight_layout()
    out = out_dir / "gallery_sweep_part_diversity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Plot 3 — Location diversity gap
# ---------------------------------------------------------------------------

def plot_location_diversity(data: dict, out_dir: Path, deployment_target: float) -> None:
    ld_block = data.get("location_diversity", {})
    per_max_locs = ld_block.get("per_max_locs", {})
    if not per_max_locs:
        print("No location_diversity data found — skipping plot 3.")
        return

    k_shot = ld_block.get("k_shot", "?")

    # Sort numeric keys ascending, "all" at the end.
    numeric_keys = sorted([k for k in per_max_locs if k != "all"], key=int)
    keys_ordered = numeric_keys + (["all"] if "all" in per_max_locs else [])
    x_labels = [("All" if k == "all" else str(k)) for k in keys_ordered]
    means = [per_max_locs[k]["mean_accuracy"] for k in keys_ordered]
    stds = [per_max_locs[k]["std_accuracy"] for k in keys_ordered]

    fig, ax = plt.subplots(figsize=(8, 5))
    xs = list(range(len(keys_ordered)))

    ax.plot(xs, [m * 100 for m in means], "s-", color="#2E7D32", lw=2.5, ms=8,
            label="Mean accuracy (over folds)")
    ax.fill_between(
        xs,
        [(m - s) * 100 for m, s in zip(means, stds)],
        [(m + s) * 100 for m, s in zip(means, stds)],
        alpha=0.18, color="#2E7D32", label="±1 std (over folds)",
    )

    for x, m in zip(xs, means):
        ax.annotate(
            f"{m*100:.1f}%", (x, m * 100),
            textcoords="offset points", xytext=(0, 9),
            ha="center", fontsize=8, color="#2E7D32",
        )

    ax.axhline(
        deployment_target * 100, ls="--", color="#E53935", lw=1.5,
        label=f"Target ({deployment_target*100:.0f}%)",
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Max gallery source locations per fold", fontsize=11)
    ax.set_ylabel("LOLO Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(
        f"Gallery Location Diversity Effect on LOLO Accuracy\n"
        f"(k={k_shot}, DINOv3 ViT-S+/16 LP, n_query=10)",
        fontsize=12,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = out_dir / "gallery_sweep_location_diversity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Interactive HTML (Plotly)
# ---------------------------------------------------------------------------

def make_plotly_html(data: dict, out_dir: Path, deployment_target: float) -> None:
    if not HAS_PLOTLY:
        print("plotly not installed — skipping HTML output.")
        return

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            "1 — Quantity Gap (k-sweep)",
            "2 — View Diversity Gap",
            "3 — Location Diversity Gap",
        ],
        horizontal_spacing=0.10,
    )

    # ── Panel 1: quantity ────────────────────────────────────────────────
    qs = data.get("quantity_sweep", {}).get("per_k", {})
    if qs:
        k_values = sorted(int(k) for k in qs)
        means = [qs[str(k)]["mean_accuracy"] * 100 for k in k_values]
        stds = [qs[str(k)]["std_accuracy"] * 100 for k in k_values]
        k_labels = [str(k) for k in k_values]
        fig.add_trace(go.Scatter(
            x=k_labels, y=[m + s for m, s in zip(means, stds)],
            fill=None, mode="lines", line_color="rgba(25,118,210,0)", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=k_labels, y=[m - s for m, s in zip(means, stds)],
            fill="tonexty", mode="lines", line_color="rgba(25,118,210,0)",
            fillcolor="rgba(25,118,210,0.15)", name="±1 std", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=k_labels, y=means, mode="lines+markers+text",
            name="Quantity sweep",
            line=dict(color="#1976D2", width=2.5),
            marker=dict(size=8),
            text=[f"{m:.1f}%" for m in means],
            textposition="top center",
            hovertemplate="k=%{x}<br>acc=%{y:.1f}%<extra></extra>",
        ), row=1, col=1)
        fig.add_hline(
            y=deployment_target * 100, line_dash="dash",
            line_color="#E53935", row=1, col=1,
        )

    # ── Panel 2: part diversity ──────────────────────────────────────────
    per_strat = data.get("part_diversity", {}).get("per_strategy", {})
    if per_strat:
        only_entries = sorted(
            [(s, v["mean_accuracy"]) for s, v in per_strat.items()
             if s not in ("part_balanced", "random_k")],
            key=lambda x: x[1], reverse=True,
        )
        order = ["part_balanced", "random_k"] + [s for s, _ in only_entries]
        strats = [s for s in order if s in per_strat]
        vals = [per_strat[s]["mean_accuracy"] * 100 for s in strats]
        strat_colors = [
            "#2E7D32" if s == "part_balanced" else "#616161" if s == "random_k" else "#E65100"
            for s in strats
        ]
        fig.add_trace(go.Bar(
            x=vals, y=strats, orientation="h",
            marker_color=strat_colors,
            name="Part diversity",
            hovertemplate="%{y}<br>acc=%{x:.1f}%<extra></extra>",
            showlegend=False,
        ), row=1, col=2)

    # ── Panel 3: location diversity ──────────────────────────────────────
    per_ml = data.get("location_diversity", {}).get("per_max_locs", {})
    if per_ml:
        numeric_keys = sorted([k for k in per_ml if k != "all"], key=int)
        keys_ordered = numeric_keys + (["all"] if "all" in per_ml else [])
        ld_means = [per_ml[k]["mean_accuracy"] * 100 for k in keys_ordered]
        ld_stds = [per_ml[k]["std_accuracy"] * 100 for k in keys_ordered]
        ld_labels = [str(k) for k in keys_ordered]
        fig.add_trace(go.Scatter(
            x=ld_labels, y=[m + s for m, s in zip(ld_means, ld_stds)],
            fill=None, mode="lines", line_color="rgba(46,125,50,0)", showlegend=False,
        ), row=1, col=3)
        fig.add_trace(go.Scatter(
            x=ld_labels, y=[m - s for m, s in zip(ld_means, ld_stds)],
            fill="tonexty", mode="lines", line_color="rgba(46,125,50,0)",
            fillcolor="rgba(46,125,50,0.15)", showlegend=False,
        ), row=1, col=3)
        fig.add_trace(go.Scatter(
            x=ld_labels, y=ld_means, mode="lines+markers+text",
            name="Location diversity",
            line=dict(color="#2E7D32", width=2.5),
            marker=dict(symbol="square", size=8),
            text=[f"{m:.1f}%" for m in ld_means],
            textposition="top center",
            hovertemplate="max_locs=%{x}<br>acc=%{y:.1f}%<extra></extra>",
        ), row=1, col=3)
        fig.add_hline(
            y=deployment_target * 100, line_dash="dash",
            line_color="#E53935", row=1, col=3,
        )

    fig.update_layout(
        title=dict(
            text="Gallery Coverage Sweep — Prototype Gap Healing<br>"
                 "<sup>DINOv3 ViT-S+/16 LP · LOLO evaluation · n_query=10 · 3 gallery seeds</sup>",
            x=0.5,
        ),
        height=520,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee", ticksuffix="%",
                     row=1, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee", ticksuffix="%",
                     row=1, col=3)

    out = out_dir / "gallery_sweep.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize gallery_sweep results (3 gap types)."
    )
    parser.add_argument(
        "--results",
        default="results/lolo_gallery_sweep_dinov3_results.json",
        help="Path to lolo_gallery_sweep_results.json",
    )
    parser.add_argument(
        "--deployment-target",
        type=float,
        default=0.90,
        metavar="FRAC",
        help="Horizontal target line on accuracy plots (default: 0.90)",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures/lolo_gallery_sweep_dinov3",
        help="Directory for output figures",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.results) as f:
        data = json.load(f)

    plot_quantity(data, out_dir, args.deployment_target)
    plot_part_diversity(data, out_dir)
    plot_location_diversity(data, out_dir, args.deployment_target)
    make_plotly_html(data, out_dir, args.deployment_target)
    print("\nDone.")


if __name__ == "__main__":
    main()
