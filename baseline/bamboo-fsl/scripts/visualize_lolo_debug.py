#!/usr/bin/env python3
"""Debug dashboard for LOLO eval results (the instrumentation added to eval_lolo.py).

Reads ONE lolo_results.json and emits a single self-contained HTML report aimed
at *diagnosing why accuracy is low* — not just reporting it. Per the project's
"visualise from results only" rule, it reads nothing but the result file (the
embedded ``dataset`` block makes it self-describing).

Sections:
  1. Confusion matrix    — true -> predicted, row-normalised (recall on the
                           diagonal), counts on hover. Profile toggle buttons.
                           THE panel for "what is each species mistaken for".
  2. Per-species accuracy — clean vs each profile, sorted worst-first.
  3. Worst folds         — per-location overall accuracy, sorted worst-first,
                           with camera type + skipped-species count on hover.
  4. Confidence diagnostics — mean confidence / true-class prob, split by
                           correct vs incorrect prediction, per profile.
                           Confident-and-wrong => systematic confusion / label
                           issue; low-confidence-wrong => hard boundary.
  5. Confident-wrong table — the most confident mistakes (location, true->pred,
                           confidence, true-class prob, seed).
  6. Gallery audit       — location x species heatmap of how many distinct
                           gallery locations each species drew from for that
                           fold; fallback cells flagged. Narrow galleries are a
                           prime suspect for poor cross-site generalisation.

Usage (from bamboo-fsl project root, via the project .venv)::

    python scripts/visualize_lolo_debug.py
    python scripts/visualize_lolo_debug.py --experiment eval_lolo_dino_lp_50shot_q10_multiseed
    python scripts/visualize_lolo_debug.py --results results/<name>/lolo_results.json

Output: results/figures/lolo_debug_<experiment_name>.html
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

# Red -> green accuracy scale, shared with visualize_lolo_heatmap.py for consistency.
ACC_SCALE = [
    [0.00, "#d73027"], [0.25, "#f46d43"], [0.50, "#fdae61"], [0.65, "#fee08b"],
    [0.75, "#d9ef8b"], [0.90, "#91cf60"], [1.00, "#1a9850"],
]


# ── Result loading ──────────────────────────────────────────────────────────

def _find_results(args: argparse.Namespace) -> Path:
    """Resolve which lolo_results.json to load (explicit, by name, or newest)."""
    if args.results:
        p = Path(args.results)
        if not p.is_absolute():
            p = BASE / p
        return p
    if args.experiment:
        return RESULTS / args.experiment / "lolo_results.json"
    # Newest lolo_results.json under results/
    candidates = sorted(
        RESULTS.glob("*/lolo_results.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not candidates:
        raise FileNotFoundError(
            f"No */lolo_results.json under {RESULTS}. Run eval_lolo.py first, "
            "or pass --results / --experiment."
        )
    return candidates[0]


# ── Section 1: confusion matrix (per profile, row-normalised) ─────────────────

def fig_confusion(data: dict) -> go.Figure:
    class_names: List[str] = data["class_names"]
    profiles: List[str] = data["profile_names"]
    n = len(class_names)

    traces = []
    for pi, pname in enumerate(profiles):
        cm = np.asarray(data["summaries_by_profile"][pname]["confusion_matrix"], dtype=float)
        row_tot = cm.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            cm_norm = np.where(row_tot > 0, cm / row_tot, np.nan)  # recall per true class

        text = np.empty((n, n), dtype=object)
        for i in range(n):
            tot = int(row_tot[i, 0])
            for j in range(n):
                if tot == 0:
                    text[i, j] = (
                        f"true: <b>{class_names[i]}</b><br>"
                        f"<i>never queried (single-location / absent)</i>"
                    )
                else:
                    cnt = int(cm[i, j])
                    pct = cm_norm[i, j]
                    tag = "  (correct)" if i == j else ""
                    text[i, j] = (
                        f"true: <b>{class_names[i]}</b>{tag}<br>"
                        f"pred: <b>{class_names[j]}</b><br>"
                        f"count: {cnt} / {tot}<br>"
                        f"row %: {pct:.1%}"
                    )

        traces.append(go.Heatmap(
            x=class_names, y=class_names, z=cm_norm.tolist(),
            text=text.tolist(), hoverinfo="text",
            zmin=0, zmax=1, colorscale="Blues",
            colorbar=dict(title="row %", tickformat=".0%", thickness=16, len=0.85),
            xgap=1, ygap=1, visible=(pi == 0), name=pname,
        ))

    fig = go.Figure(data=traces)
    buttons = [
        dict(label=pn, method="update",
             args=[{"visible": [k == pi for k in range(len(profiles))]},
                   {"title": f"<b>Confusion matrix</b> (row-normalised, profile: {pn})"}])
        for pi, pn in enumerate(profiles)
    ]
    fig.update_layout(
        title=f"<b>Confusion matrix</b> (row-normalised, profile: {profiles[0]})",
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12,
                          xanchor="left", yanchor="top", showactive=True,
                          buttons=buttons, bgcolor="#f0f0f0", bordercolor="#aaa")]
        if len(profiles) > 1 else [],
        xaxis=dict(title="predicted", side="top", tickangle=45, fixedrange=True),
        yaxis=dict(title="true", autorange="reversed", fixedrange=True),
        width=860, height=820, margin=dict(l=160, r=80, t=150, b=40),
        plot_bgcolor="#e8e8e8", font=dict(family="Arial, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_family="monospace", align="left"),
    )
    return fig


# ── Section 2: per-species accuracy +/- std (sorted worst-first) ──────────────

def _species_fold_stats(data: dict, profile: str) -> Dict[str, tuple]:
    """Per-species fold-mean accuracy + std across the scored folds.

    Returns {species: (mean, std, n_scored_folds)}; mean is None for species
    never scored as query (the single-location ones). std uses ddof=1 (0 when a
    species was scored in only one fold). This is the same basis as the report's
    per-species table — pooled per_species_accuracy carries no variability.
    """
    class_names: List[str] = data["class_names"]
    acc: Dict[str, List[float]] = {c: [] for c in class_names}
    for ld in data["per_location"].values():
        ps = ld["per_profile"].get(profile, {}).get("per_species", {})
        for c in class_names:
            v = ps.get(c)
            if isinstance(v, dict) and "accuracy" in v and not v.get("skipped"):
                acc[c].append(v["accuracy"])
    stats: Dict[str, tuple] = {}
    for c in class_names:
        vals = np.asarray(acc[c], dtype=float)
        if vals.size == 0:
            stats[c] = (None, 0.0, 0)
        else:
            std = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            stats[c] = (float(vals.mean()), std, int(vals.size))
    return stats


def fig_species_accuracy(data: dict) -> go.Figure:
    """Pooled per-species accuracy: clean vs each profile (comparison view)."""
    class_names: List[str] = data["class_names"]
    profiles: List[str] = data["profile_names"]

    # Order species by clean accuracy (ascending); drop N/A (single-location).
    clean_acc = data["summaries_by_profile"]["clean"]["per_species_accuracy"]
    scored = [c for c in class_names if clean_acc.get(c) is not None]
    scored.sort(key=lambda c: clean_acc[c])

    fig = go.Figure()
    for pname in profiles:
        pa = data["summaries_by_profile"][pname]["per_species_accuracy"]
        fig.add_bar(
            x=[pa[c] for c in scored], y=scored, orientation="h", name=pname,
            text=[f"{pa[c]:.1%}" if pa[c] is not None else "" for c in scored],
            textposition="auto",
            hovertemplate="%{y}<br>" + pname + ": %{x:.1%}<extra></extra>",
        )
    fig.update_layout(
        title="<b>Per-species accuracy</b> (pooled, clean vs profiles, worst-first)",
        barmode="group", xaxis=dict(title="accuracy", tickformat=".0%", range=[0, 1]),
        yaxis=dict(title="species"),
        width=860, height=460, margin=dict(l=160, r=40, t=70, b=50),
        plot_bgcolor="#fafafa", font=dict(family="Arial, sans-serif"),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def fig_species_accuracy_std(data: dict, profiles: Optional[List[str]] = None) -> go.Figure:
    """Standalone figure: per-species fold-mean accuracy +/- std across folds.

    ``profiles`` restricts which camera profiles are drawn (default: all). Pass
    ``["clean"]`` for a single-profile view.
    """
    class_names: List[str] = data["class_names"]
    profiles = profiles or data["profile_names"]

    stats_by_profile = {p: _species_fold_stats(data, p) for p in profiles}
    clean_stats = _species_fold_stats(data, "clean")
    # Order species by clean fold-mean (ascending); drop N/A (single-location).
    scored = [c for c in class_names if clean_stats[c][0] is not None]
    scored.sort(key=lambda c: clean_stats[c][0])

    fig = go.Figure()
    for pname in profiles:
        st = stats_by_profile[pname]
        means = [st[c][0] for c in scored]
        stds  = [st[c][1] for c in scored]
        nfold = [st[c][2] for c in scored]
        fig.add_bar(
            x=means, y=scored, orientation="h", name=pname,
            error_x=dict(type="data", array=stds, visible=True, thickness=1, width=4),
            text=[f"{m:.1%}" for m in means], textposition="auto",
            customdata=list(zip(stds, nfold)),
            hovertemplate=("%{y}<br>" + pname +
                           ": %{x:.1%} &plusmn; %{customdata[0]:.1%} "
                           "(n=%{customdata[1]} folds)<extra></extra>"),
        )
    scope = profiles[0] if len(profiles) == 1 else "all profiles"
    fig.update_layout(
        title=f"<b>Per-species accuracy &plusmn; std</b> ({scope}, fold-mean across scored folds, worst-first)",
        barmode="group", xaxis=dict(title="accuracy", tickformat=".0%", range=[0, 1.05]),
        yaxis=dict(title="species"),
        width=860, height=460, margin=dict(l=160, r=40, t=70, b=50),
        plot_bgcolor="#fafafa", font=dict(family="Arial, sans-serif"),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


# ── Section 3: worst folds (per-location overall accuracy) ────────────────────

def fig_worst_folds(data: dict) -> go.Figure:
    per_loc = data["per_location"]
    rows = []
    for loc, ld in per_loc.items():
        clean = ld["per_profile"].get("clean")
        if not clean:
            continue
        rows.append((
            loc, clean["accuracy"], clean.get("accuracy_std", 0.0),
            ld.get("held_out_camera", "?"), ld.get("n_skipped_species", 0),
            ld.get("skipped_species", []),
        ))
    rows.sort(key=lambda r: r[1])  # ascending accuracy

    locs = [r[0] for r in rows]
    accs = [r[1] for r in rows]
    fig = go.Figure(go.Bar(
        x=accs, y=locs, orientation="h",
        marker=dict(color=accs, colorscale=ACC_SCALE, cmin=0, cmax=1,
                    colorbar=dict(title="acc", tickformat=".0%", thickness=14, len=0.7)),
        error_x=dict(type="data", array=[r[2] for r in rows], visible=True, thickness=1),
        text=[f"{a:.0%}" for a in accs], textposition="auto",
        customdata=[[r[3], r[4], ", ".join(r[5]) or "-"] for r in rows],
        hovertemplate=("<b>%{y}</b><br>clean acc: %{x:.1%}<br>"
                       "camera: %{customdata[0]}<br>skipped species (%{customdata[1]}): "
                       "%{customdata[2]}<extra></extra>"),
    ))
    fig.update_layout(
        title="<b>Worst folds</b> (held-out location, clean accuracy +/- seed std)",
        xaxis=dict(title="accuracy", tickformat=".0%", range=[0, 1.05]),
        yaxis=dict(autorange="reversed", tickfont=dict(size=9)),
        width=860, height=max(420, 18 * len(locs)), margin=dict(l=230, r=60, t=70, b=50),
        plot_bgcolor="#fafafa", font=dict(family="Arial, sans-serif"),
    )
    return fig


# ── Section 4: confidence diagnostics ─────────────────────────────────────────

def fig_confidence(data: dict) -> go.Figure:
    profiles: List[str] = data["profile_names"]
    metrics = [
        ("correct / mean_confidence", "correct", "mean_confidence"),
        ("incorrect / mean_confidence", "incorrect", "mean_confidence"),
        ("incorrect / mean_true_prob", "incorrect", "mean_true_prob"),
    ]
    fig = go.Figure()
    for label, bucket, key in metrics:
        vals, hover = [], []
        for pname in profiles:
            cd = data["summaries_by_profile"][pname]["confidence_diagnostics"]
            v = cd[bucket].get(key)
            vals.append(v if v is not None else 0.0)
            hover.append(f"n={cd[bucket]['n']}")
        fig.add_bar(x=profiles, y=vals, name=label, text=hover, textposition="auto")
    fig.update_layout(
        title=("<b>Confidence diagnostics</b> — confident-and-wrong points at "
               "systematic confusion; low-confidence-wrong points at hard boundaries"),
        barmode="group", yaxis=dict(title="softmax probability", range=[0, 1]),
        xaxis=dict(title="profile"),
        width=860, height=420, margin=dict(l=70, r=40, t=90, b=50),
        plot_bgcolor="#fafafa", font=dict(family="Arial, sans-serif"),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


# ── Section 5: confident-wrong table (HTML) ───────────────────────────────────

def html_confident_wrong(data: dict, profile: str = "clean", top: int = 30) -> str:
    cw = data["summaries_by_profile"][profile].get("confident_wrong", [])[:top]
    if not cw:
        return "<p><i>No confident-wrong records.</i></p>"
    head = ("<tr><th>#</th><th>location</th><th>true</th><th>&rarr; pred</th>"
            "<th>confidence</th><th>true&nbsp;prob</th><th>seed</th></tr>")
    body = []
    for i, r in enumerate(cw, 1):
        conf = r["confidence"]
        # red intensity scales with confidence of the mistake
        bg = f"rgba(215,48,39,{0.12 + 0.5 * conf:.2f})"
        body.append(
            f"<tr style='background:{bg}'><td>{i}</td><td>{r['location']}</td>"
            f"<td>{r['true']}</td><td>&rarr; <b>{r['pred']}</b></td>"
            f"<td>{conf:.1%}</td><td>{r['true_prob']:.1%}</td><td>{r['seed']}</td></tr>"
        )
    return (
        f"<p style='color:#555'>Most confident mistakes (profile: <b>{profile}</b>, "
        f"top {len(cw)}). High confidence + low true-prob = the model is sure and wrong.</p>"
        "<table class='cw'>" + head + "".join(body) + "</table>"
    )


# ── Gallery audit heatmap ─────────────────────────────────────────────────────

def fig_gallery_audit(data: dict) -> go.Figure:
    class_names: List[str] = data["class_names"]
    per_loc = data["per_location"]
    locs = sorted(per_loc.keys())
    n_loc, n_sp = len(locs), len(class_names)

    z = np.full((n_loc, n_sp), np.nan)
    text = np.empty((n_loc, n_sp), dtype=object)
    for i, loc in enumerate(locs):
        audit = per_loc[loc].get("gallery_audit", {})
        for j, sp in enumerate(class_names):
            a = audit.get(sp)
            if a is None:
                text[i, j] = f"<b>{loc}</b><br>{sp}<br><i>no data</i>"
                continue
            z[i, j] = a["n_gallery_locations"]
            fb = " <b>[FALLBACK]</b>" if a["used_fallback"] else ""
            glocs = ", ".join(a.get("gallery_locations", [])) or "-"
            text[i, j] = (
                f"<b>{loc}</b><br>{sp}{fb}<br>"
                f"gallery locations: {a['n_gallery_locations']}<br>"
                f"images outside held-out: {a['n_outside_heldout']} / {a['n_total']}<br>"
                f"from: {glocs}"
            )

    fig = go.Figure(go.Heatmap(
        x=class_names, y=locs, z=z.tolist(), text=text.tolist(), hoverinfo="text",
        colorscale="Viridis", colorbar=dict(title="# gallery<br>locations", thickness=16, len=0.8),
        xgap=1, ygap=1,
    ))
    fig.update_layout(
        title=("<b>Gallery audit</b> — distinct gallery locations per species per fold "
               "(low = narrow prototype; hover flags fallback)"),
        xaxis=dict(title="species", side="top", tickangle=45, fixedrange=True),
        yaxis=dict(title="held-out location", autorange="reversed",
                   tickfont=dict(size=9), fixedrange=True),
        width=860, height=max(500, 18 * n_loc), margin=dict(l=230, r=80, t=130, b=40),
        plot_bgcolor="#e8e8e8", font=dict(family="Arial, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_family="monospace", align="left"),
    )
    return fig


# ── Report assembly ───────────────────────────────────────────────────────────

def _header_html(data: dict) -> str:
    ds = data.get("dataset", {})
    sb = data["summaries_by_profile"]
    prof_means = "  |  ".join(
        f"{p}: <b>{sb[p]['mean_accuracy']:.2%}</b>" for p in data["profile_names"]
    )
    excl = data.get("n_flagged_excluded", 0)
    return (
        f"<h1>LOLO debug report — {data['experiment_name']}</h1>"
        f"<p class='meta'>backbone: {data.get('backbone','?')} &middot; classifier: "
        f"{data.get('classifier','?')} &middot; k={data.get('k_shot','?')} &middot; "
        f"q={data.get('n_query','?')} &middot; seeds={data.get('n_gallery_seeds','?')} &middot; "
        f"images: {ds.get('n_samples_used','?')} &middot; flagged-excluded: {excl} &middot; "
        f"locations: {ds.get('n_locations','?')}</p>"
        f"<p class='meta'>fold-mean accuracy &mdash; {prof_means}</p>"
    )


STYLE = """
<style>
  body { font-family: Arial, sans-serif; margin: 24px; color: #222; background:#fff; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  h2 { font-size: 17px; margin: 28px 0 6px; border-bottom: 2px solid #eee; padding-bottom: 4px; }
  .meta { color:#555; font-size:13px; margin:2px 0; }
  .section { margin-bottom: 12px; }
  table.cw { border-collapse: collapse; font-size: 13px; }
  table.cw th, table.cw td { border: 1px solid #ddd; padding: 4px 9px; text-align: left; }
  table.cw th { background: #f0f0f0; }
</style>
"""


def build_report(results_path: Path) -> Path:
    with open(results_path) as f:
        data = json.load(f)

    sections = [
        ("Confusion matrix", fig_confusion(data).to_html(full_html=False, include_plotlyjs="cdn")),
        ("Per-species accuracy", fig_species_accuracy(data).to_html(full_html=False, include_plotlyjs=False)),
        ("Per-species accuracy +/- std (all profiles)", fig_species_accuracy_std(data).to_html(full_html=False, include_plotlyjs=False)),
        ("Per-species accuracy +/- std (clean only)", fig_species_accuracy_std(data, ["clean"]).to_html(full_html=False, include_plotlyjs=False)),
        ("Worst folds", fig_worst_folds(data).to_html(full_html=False, include_plotlyjs=False)),
        ("Confidence diagnostics", fig_confidence(data).to_html(full_html=False, include_plotlyjs=False)),
        ("Most confident mistakes", html_confident_wrong(data)),
        ("Gallery audit", fig_gallery_audit(data).to_html(full_html=False, include_plotlyjs=False)),
    ]
    body = _header_html(data) + "".join(
        f"<div class='section'><h2>{title}</h2>{content}</div>" for title, content in sections
    )
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'>{STYLE}</head><body>{body}</body></html>"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"lolo_debug_{data['experiment_name']}.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved: {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="Path to a lolo_results.json (absolute or repo-relative).")
    ap.add_argument("--experiment", help="Experiment name under results/ (uses its lolo_results.json).")
    args = ap.parse_args()

    results_path = _find_results(args)
    if not results_path.exists():
        raise FileNotFoundError(f"Result file not found: {results_path}")
    print(f"Loading: {results_path}")
    build_report(results_path)


if __name__ == "__main__":
    main()
