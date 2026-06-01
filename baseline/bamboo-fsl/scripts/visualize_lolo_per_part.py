#!/usr/bin/env python3
"""Visualizer for the per-part QUERY ablation (eval_lolo_per_part_query.py).

Reads ONE lolo_per_part_query_results.json and emits a single self-contained HTML
report answering: *which morphological part, queried alone, carries the LOLO
signal, and which parts drag the mixed (`all`) query down?* Per the project's
"visualise from results only" rule it reads nothing but the result file (the
embedded ``dataset`` + ``summaries`` blocks make it self-describing).

Sections:
  1. Matched per-arm accuracy   — THE headline. Over the cells where all four
                                  parts are present (so every arm scores the
                                  identical cells), pooled + cell-macro±std per
                                  arm, with delta-vs-`all` labels.
  2. Per-species x arm heatmap  — own-scope pooled accuracy per (species, arm);
                                  worst species first. Where does each part win
                                  or fail per species (e.g. yellow-tiring nodes)?
  3. Species x location grid    — per-cell accuracy with an ARM toggle; hover
                                  shows that cell's query part availability. The
                                  panel for "is yellow-tiring x ua-cmg a node vs
                                  leaf story?".
  4. Confusion matrix           — row-normalised, per-arm ARM toggle. What does a
                                  leaf-only query get mistaken for vs a node-only?

Usage (from bamboo-fsl project root, via the project .venv)::

    python scripts/visualize_lolo_per_part.py
    python scripts/visualize_lolo_per_part.py --experiment eval_lolo_perpart_k10_q5
    python scripts/visualize_lolo_per_part.py --results results/<name>/lolo_per_part_query_results.json

Output: results/figures/lolo_per_part_<experiment_name>.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
OUT_DIR = RESULTS / "figures"
RESULT_FILENAME = "lolo_per_part_query_results.json"

# Red -> green accuracy scale, shared with the other LOLO visualizers.
ACC_SCALE = [
    [0.00, "#d73027"], [0.25, "#f46d43"], [0.50, "#fdae61"], [0.65, "#fee08b"],
    [0.75, "#d9ef8b"], [0.90, "#91cf60"], [1.00, "#1a9850"],
]

# Per-arm bar colours (all is the neutral anchor; node/internode warm, leaf/whole muted).
ARM_COLOR = {
    "all": "#2c7fb8", "leaf": "#d73027", "internode_cluster": "#fdae61",
    "node": "#1a9850", "whole": "#9e9ac8",
}


def _disp(arm: str) -> str:
    return "internode" if arm == "internode_cluster" else arm


# ── Result loading ────────────────────────────────────────────────────────

def _find_results(args: argparse.Namespace) -> Path:
    if args.results:
        p = Path(args.results)
        return p if p.is_absolute() else BASE / p
    if args.experiment:
        return RESULTS / args.experiment / RESULT_FILENAME
    candidates = sorted(
        RESULTS.glob(f"*/{RESULT_FILENAME}"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not candidates:
        raise FileNotFoundError(
            f"No */{RESULT_FILENAME} under {RESULTS}. Run eval_lolo_per_part_query.py "
            "first, or pass --results / --experiment."
        )
    return candidates[0]


# ── Section 1: matched per-arm accuracy (headline) ──────────────────────────

def fig_matched(data: dict) -> go.Figure:
    arms: List[str] = data["arms"]
    m = data["summaries"]["matched"]
    pa = m["per_arm"]
    base = pa["all"]["pooled_accuracy"]

    pooled = [pa[a]["pooled_accuracy"] for a in arms]
    macro  = [pa[a]["cell_macro_accuracy"] for a in arms]
    mstd   = [pa[a]["cell_macro_std"] or 0 for a in arms]
    labels = [_disp(a) for a in arms]

    fig = go.Figure()
    fig.add_bar(
        name="pooled (group-weighted)", x=labels,
        y=[p * 100 if p is not None else None for p in pooled],
        marker_color=[ARM_COLOR.get(a, "#777") for a in arms],
        text=[
            f"{p*100:.0f}%<br>{(p-base)*100:+.0f}" if (p is not None and base is not None) else ""
            for p in pooled
        ],
        textposition="outside",
        hovertemplate="%{x} (pooled): %{y:.1f}%<extra></extra>",
    )
    fig.add_bar(
        name="cell-macro (±std across cells)", x=labels,
        y=[mm * 100 if mm is not None else None for mm in macro],
        marker_color="rgba(120,120,120,0.45)",
        error_y={"type": "data", "array": [s * 100 for s in mstd], "visible": True},
        hovertemplate="%{x} (cell-macro): %{y:.1f}%<extra></extra>",
    )
    if base is not None:
        fig.add_hline(
            y=base * 100, line_dash="dash", line_color="#2c7fb8",
            annotation_text="all (mixed query)", annotation_position="top left",
        )
    fig.update_layout(
        title=(f"<b>Matched per-arm accuracy</b> — {m['n_matched_cells']} cells with all 4 "
               "parts present (every arm scores the identical cells)<br>"
               "<sup>label = pooled% and Δ vs all (pts). Bars above the dashed line beat "
               "the mixed query; below = that part drags it down.</sup>"),
        barmode="group", yaxis=dict(title="accuracy (%)", range=[0, 108]),
        xaxis=dict(title="query part"),
        width=860, height=520, margin=dict(l=70, r=40, t=110, b=50),
        plot_bgcolor="#fafafa", font=dict(family="Arial, sans-serif"),
        legend=dict(orientation="h", y=1.14, x=0),
    )
    return fig


# ── Section 2: per-species x arm heatmap (own scope) ────────────────────────

def fig_species_arm(data: dict) -> go.Figure:
    arms: List[str] = data["arms"]
    class_names: List[str] = data["dataset"]["class_names"]
    per_arm = data["summaries"]["per_arm"]

    # Species scored by the `all` arm, worst-first.
    all_acc = per_arm["all"]["per_species_accuracy"]
    scored = [c for c in class_names if all_acc.get(c) is not None]
    scored.sort(key=lambda c: all_acc[c])

    z = np.full((len(scored), len(arms)), np.nan)
    text = [["" for _ in arms] for _ in scored]
    for i, sp in enumerate(scored):
        for j, a in enumerate(arms):
            v = per_arm[a]["per_species_accuracy"].get(sp)
            if v is not None:
                z[i, j] = v
                text[i][j] = f"{v*100:.0f}"

    fig = go.Figure(go.Heatmap(
        x=[_disp(a) for a in arms], y=scored, z=z, text=text, texttemplate="%{text}",
        textfont={"size": 12}, zmin=0, zmax=1, colorscale=ACC_SCALE,
        xgap=2, ygap=2, colorbar=dict(title="acc", tickformat=".0%", thickness=16),
        hovertemplate="species=%{y}<br>arm=%{x}<br>acc=%{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title=("<b>Per-species × query-part accuracy</b> (own-scope pooled; worst species first)"
               "<br><sup>blank = species has no images of that part across the held-out sites "
               "it is scored at</sup>"),
        xaxis=dict(title="query part", side="bottom"),
        yaxis=dict(title="species", autorange="reversed"),
        width=760, height=max(420, 40 * len(scored) + 160),
        margin=dict(l=160, r=40, t=110, b=50),
        plot_bgcolor="#e8e8e8", font=dict(family="Arial, sans-serif"),
    )
    return fig


# ── Section 3: species x location grid with arm toggle ──────────────────────

def fig_cell_grid(data: dict) -> go.Figure:
    arms: List[str] = data["arms"]
    class_names: List[str] = data["dataset"]["class_names"]
    per_location: Dict[str, dict] = data["per_location"]
    locs = list(per_location.keys())

    # Order: species worst-first by `all`-arm own-scope; locations worst-first by
    # `all`-arm per-location accuracy.
    all_acc = data["summaries"]["per_arm"]["all"]["per_species_accuracy"]
    species = [c for c in class_names if all_acc.get(c) is not None]
    species.sort(key=lambda c: all_acc[c])
    loc_all_acc = {
        loc: per_location[loc]["arms"]["all"]["accuracy"] for loc in locs
    }
    locs.sort(key=lambda l: loc_all_acc[l])

    def _hover_avail(loc: str, sp: str) -> str:
        avail = per_location[loc].get("query_part_availability", {}).get(sp, {})
        if not avail:
            return ""
        return "  ".join(f"{_disp(p)}={avail.get(p, 0)}" for p in ("leaf", "internode_cluster", "node", "whole"))

    traces = []
    for ai, arm in enumerate(arms):
        z = np.full((len(species), len(locs)), np.nan)
        text = [["" for _ in locs] for _ in species]
        hover = [["" for _ in locs] for _ in species]
        for i, sp in enumerate(species):
            for j, loc in enumerate(locs):
                entry = per_location[loc]["arms"][arm]["per_species"].get(sp)
                if entry is None or entry.get("n_groups", 0) == 0:
                    continue
                acc = entry["accuracy"]
                z[i, j] = acc
                text[i][j] = f"{acc*100:.0f}"
                hover[i][j] = (
                    f"<b>{sp}</b> @ {loc}<br>arm: {_disp(arm)}<br>"
                    f"acc: {acc:.2f}  (n_img={entry.get('n_images')}, "
                    f"n_groups={entry.get('n_groups')})<br>"
                    f"avail: {_hover_avail(loc, sp)}"
                )
        traces.append(go.Heatmap(
            x=locs, y=species, z=z, text=text, texttemplate="%{text}",
            textfont={"size": 11}, zmin=0, zmax=1, colorscale=ACC_SCALE,
            xgap=1, ygap=1, visible=(ai == 0), name=_disp(arm),
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            colorbar=dict(title="acc", tickformat=".0%", thickness=16),
        ))

    buttons = [
        dict(label=_disp(a), method="update",
             args=[{"visible": [k == ai for k in range(len(arms))]},
                   {"title": f"<b>Species × location accuracy</b> — query arm: {_disp(a)}"}])
        for ai, a in enumerate(arms)
    ]
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"<b>Species × location accuracy</b> — query arm: {_disp(arms[0])}",
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.13,
                          xanchor="left", yanchor="top", showactive=True,
                          buttons=buttons, bgcolor="#f0f0f0", bordercolor="#aaa")],
        xaxis=dict(title="held-out location", tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(title="species", autorange="reversed"),
        width=max(1100, 30 * len(locs)), height=max(520, 42 * len(species) + 180),
        margin=dict(l=160, r=40, t=130, b=180),
        plot_bgcolor="#e8e8e8", font=dict(family="Arial, sans-serif"),
        hoverlabel=dict(bgcolor="white", align="left"),
    )
    return fig


# ── Section 4: confusion matrix with arm toggle ─────────────────────────────

def fig_confusion(data: dict) -> go.Figure:
    arms: List[str] = data["arms"]
    class_names: List[str] = data["dataset"]["class_names"]
    n = len(class_names)
    per_arm = data["summaries"]["per_arm"]

    traces = []
    for ai, arm in enumerate(arms):
        cm = np.asarray(per_arm[arm]["confusion_matrix"], dtype=float)
        row_tot = cm.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            norm = np.where(row_tot > 0, cm / row_tot, np.nan)
        text = np.empty((n, n), dtype=object)
        for i in range(n):
            tot = int(row_tot[i, 0])
            for j in range(n):
                if tot == 0:
                    text[i, j] = f"true: <b>{class_names[i]}</b><br><i>not queried for this arm</i>"
                else:
                    tag = "  (correct)" if i == j else ""
                    text[i, j] = (
                        f"true: <b>{class_names[i]}</b>{tag}<br>pred: <b>{class_names[j]}</b><br>"
                        f"count: {int(cm[i, j])} / {tot}<br>row %: {norm[i, j]:.1%}"
                    )
        traces.append(go.Heatmap(
            x=class_names, y=class_names, z=norm.tolist(), text=text.tolist(),
            hoverinfo="text", zmin=0, zmax=1, colorscale="Blues",
            colorbar=dict(title="row %", tickformat=".0%", thickness=16),
            xgap=1, ygap=1, visible=(ai == 0), name=_disp(arm),
        ))

    buttons = [
        dict(label=_disp(a), method="update",
             args=[{"visible": [k == ai for k in range(len(arms))]},
                   {"title": f"<b>Confusion matrix</b> (row-normalised) — query arm: {_disp(a)}"}])
        for ai, a in enumerate(arms)
    ]
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"<b>Confusion matrix</b> (row-normalised) — query arm: {_disp(arms[0])}",
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12,
                          xanchor="left", yanchor="top", showactive=True,
                          buttons=buttons, bgcolor="#f0f0f0", bordercolor="#aaa")],
        xaxis=dict(title="predicted", side="top", tickangle=45, fixedrange=True),
        yaxis=dict(title="true", autorange="reversed", fixedrange=True),
        width=860, height=820, margin=dict(l=160, r=80, t=150, b=40),
        plot_bgcolor="#e8e8e8", font=dict(family="Arial, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_family="monospace", align="left"),
    )
    return fig


# ── Report assembly ─────────────────────────────────────────────────────────

def _header_html(data: dict) -> str:
    cfg = data.get("config", {})
    pa = data["summaries"]["per_arm"]
    arm_means = "  |  ".join(
        f"{_disp(a)}: <b>{pa[a]['pooled_accuracy']:.1%}</b>"
        for a in data["arms"] if pa[a]["pooled_accuracy"] is not None
    )
    excl = data["dataset"].get("excluded_cells", [])
    excl_str = ", ".join(f"{c['species']}×{c['location']}" for c in excl) or "none"
    return (
        f"<h1>Per-part query ablation — {data['experiment_name']}</h1>"
        f"<p class='meta'>backbone: {cfg.get('backbone','?')} · classifier: "
        f"{cfg.get('classifier','?')} · gallery k={cfg.get('k_shot','?')} (random-k, fixed) · "
        f"n_query={cfg.get('n_query','?')} · seeds={cfg.get('n_gallery_seeds','?')} · "
        f"excluded cells: {excl_str}</p>"
        f"<p class='meta'>pooled accuracy by arm (own scope) — {arm_means}</p>"
    )


STYLE = """
<style>
  body { font-family: Arial, sans-serif; margin: 24px; color: #222; background:#fff; max-width: 1700px; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  h2 { font-size: 17px; margin: 28px 0 6px; border-bottom: 2px solid #eee; padding-bottom: 4px; }
  .meta { color:#555; font-size:13px; margin:2px 0; }
  .section { margin-bottom: 12px; overflow-x: auto; }
</style>
"""


def build_report(results_path: Path) -> Path:
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)

    sections = [
        ("1. Matched per-arm accuracy (headline)",
         fig_matched(data).to_html(full_html=False, include_plotlyjs="cdn")),
        ("2. Per-species × query-part accuracy",
         fig_species_arm(data).to_html(full_html=False, include_plotlyjs=False)),
        ("3. Species × location accuracy (toggle the query arm)",
         fig_cell_grid(data).to_html(full_html=False, include_plotlyjs=False)),
        ("4. Confusion matrix (toggle the query arm)",
         fig_confusion(data).to_html(full_html=False, include_plotlyjs=False)),
    ]
    body = _header_html(data) + "".join(
        f"<div class='section'><h2>{title}</h2>{content}</div>" for title, content in sections
    )
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'>{STYLE}</head><body>{body}</body></html>"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"lolo_per_part_{data['experiment_name']}.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved: {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="Path to a lolo_per_part_query_results.json.")
    ap.add_argument("--experiment", help="Experiment name under results/.")
    args = ap.parse_args()

    results_path = _find_results(args)
    if not results_path.exists():
        raise FileNotFoundError(f"Result file not found: {results_path}")
    print(f"Loading: {results_path}")
    build_report(results_path)


if __name__ == "__main__":
    main()
