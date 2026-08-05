#!/usr/bin/env python3
"""
Interactive Plotly heatmap: per-location × per-species accuracy for LOLO experiments.

Views (switchable via buttons):
  1. Plain LOLO  (k=50, q=10, 5-seed)
  2. Part-Balanced LOLO J1  (k=4)
  3. Part-Balanced LOLO J5  (k=20)
  4. Part-Balanced LOLO J10 (k=40)

Tooltip per cell shows:
  - 5-seed mean accuracy
  - ±std across seeds  (per-species; fold-level per_seed not stored per-species)
  - estimated range  [mean-2σ, mean+2σ] clipped to [0,1]
  - number of images at that location × species
  - number of query groups
  - camera type (phone / rpi)
  - fold overall accuracy + per-seed fold accuracy (5 values)
  - For PB views: random-k accuracy + delta

Output: results/figures/lolo_heatmap.html
"""

import json
import math
import numpy as np
from pathlib import Path
import plotly.graph_objects as go

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE     = Path(__file__).resolve().parent.parent
RESULTS  = BASE / "results"
OUT_DIR  = BASE / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOLO_JSON = RESULTS / "eval_lolo_dinov3_vits_lp_20seed_clean_k20" / "lolo_results.json"
PB_J1     = RESULTS / "eval_lolo_pb_J1"  / "lolo_pb_results.json"
PB_J5     = RESULTS / "eval_lolo_pb_J5"  / "lolo_pb_results.json"
PB_J10    = RESULTS / "eval_lolo_pb_J10" / "lolo_pb_results.json"

# ── Species layout ─────────────────────────────────────────────────────────────
SPECIES_ORDER = [
    "bangto", "bolo", "botong", "budha", "chinese-bamboo",
    "green-tiring", "tinik", "unknown-species-1", "yellow-tiring",
]
SPECIES_LABELS = {
    "bangto":           "bangto",
    "bolo":             "bolo",
    "botong":           "botong",
    "budha":            "budha",
    "chinese-bamboo":   "ch-bam",
    "green-tiring":     "gr-tir",
    "tinik":            "tinik",
    "unknown-species-1":"unk-1",
    "yellow-tiring":    "ye-tir",
}

# ── Data loaders ──────────────────────────────────────────────────────────────

def load_lolo(json_path):
    """Load plain LOLO result JSON.

    Returns:
        locs       – sorted location list
        loc_meta   – {loc: {camera, overall_acc, overall_std, per_seed}}
        cells      – {(loc, sp): cell_dict}
    """
    with open(json_path) as f:
        data = json.load(f)
    per_loc = data["per_location"]
    locs = sorted(per_loc.keys())

    loc_meta = {}
    cells    = {}

    for loc in locs:
        ld    = per_loc[loc]
        cam   = ld.get("held_out_camera", "?")
        clean = ld["per_profile"]["clean"]
        loc_meta[loc] = {
            "camera":      cam,
            "overall_acc": clean["accuracy"],
            "overall_std": clean.get("accuracy_std", 0.0),
            "per_seed":    clean.get("per_seed", []),   # [{seed, accuracy}, ...]
        }
        for sp, sv in clean.get("per_species", {}).items():
            if isinstance(sv, dict) and "accuracy" in sv:
                cells[(loc, sp)] = {
                    "type":     "scored",
                    "accuracy": sv["accuracy"],
                    "std":      sv.get("accuracy_std", 0.0),
                    "n_images": sv.get("n_images", 0),
                    "n_groups": sv.get("n_groups", 0),
                }
            elif isinstance(sv, dict) and sv.get("skipped"):
                cells[(loc, sp)] = {"type": "skipped"}

    return locs, loc_meta, cells


def load_pb(json_path):
    """Load part-balanced LOLO result JSON.

    Returns same shapes as load_lolo plus j_per_part.
    Cell dicts also contain accuracy_rnd / std_rnd keys.
    """
    with open(json_path) as f:
        data = json.load(f)
    per_loc     = data["per_location"]
    j_per_part  = data["config"]["j_per_part"]
    locs        = sorted(per_loc.keys())

    loc_meta = {}
    cells    = {}

    for loc in locs:
        ld  = per_loc[loc]
        cam = ld.get("held_out_camera_type", "?")
        pb  = ld["part_balanced"]
        rnd = ld.get("random_k", {})

        loc_meta[loc] = {
            "camera":          cam,
            "overall_acc":     pb["accuracy"],
            "overall_std":     pb.get("accuracy_std", 0.0),
            "per_seed":        pb.get("per_seed", []),
            "overall_acc_rnd": rnd.get("accuracy"),
            "overall_std_rnd": rnd.get("accuracy_std", 0.0),
        }

        sp_rnd = rnd.get("per_species", {})
        for sp, sv in pb.get("per_species", {}).items():
            if isinstance(sv, dict) and "accuracy" in sv:
                rv       = sp_rnd.get(sp, {})
                rnd_acc  = rv.get("accuracy") if isinstance(rv, dict) and "accuracy" in rv else None
                rnd_std  = rv.get("accuracy_std", 0.0) if isinstance(rv, dict) else 0.0
                cells[(loc, sp)] = {
                    "type":        "scored",
                    "accuracy":    sv["accuracy"],
                    "std":         sv.get("accuracy_std", 0.0),
                    "n_images":    sv.get("n_images", 0),
                    "n_groups":    sv.get("n_groups", 0),
                    "accuracy_rnd": rnd_acc,
                    "std_rnd":      rnd_std,
                }
            elif isinstance(sv, dict) and sv.get("skipped"):
                cells[(loc, sp)] = {"type": "skipped"}

    return locs, loc_meta, cells, j_per_part


# ── Matrix builders ────────────────────────────────────────────────────────────

def _fmt_per_seed(per_seed):
    """Format fold-level per-seed accuracies into a compact string."""
    if not per_seed:
        return "n/a"
    return "  ".join(f"s{s['seed']}:{s['accuracy']:.0%}" for s in per_seed)


def build_matrices(locs, loc_meta, cells, is_pb=False):
    """Build z (accuracy) and text (hover) matrices for a single experiment view.

    Shape: [n_locations, n_species]  – y=locations, x=species (Plotly heatmap convention)
    """
    n_loc = len(locs)
    n_sp  = len(SPECIES_ORDER)

    z    = np.full((n_loc, n_sp), np.nan)
    text = np.full((n_loc, n_sp), "", dtype=object)

    for i, loc in enumerate(locs):
        meta         = loc_meta[loc]
        cam          = meta["camera"]
        overall      = meta["overall_acc"]
        overall_std  = meta["overall_std"]
        seed_str     = _fmt_per_seed(meta.get("per_seed", []))
        overall_rnd  = meta.get("overall_acc_rnd")
        overall_rnd_std = meta.get("overall_std_rnd", 0.0)

        for j, sp in enumerate(SPECIES_ORDER):
            cell = cells.get((loc, sp))

            # --- missing: species never sampled at this location ---
            if cell is None:
                text[i, j] = (
                    f"<b>{loc}</b> [{cam}]<br>"
                    f"Species: <b>{SPECIES_LABELS[sp]}</b><br>"
                    f"<i>Not present at this location</i>"
                )
                continue

            # --- skipped: single-location species ---
            if cell["type"] == "skipped":
                text[i, j] = (
                    f"<b>{loc}</b> [{cam}]<br>"
                    f"Species: <b>{SPECIES_LABELS[sp]}</b><br>"
                    f"<i>Skipped (single-location species)</i>"
                )
                continue

            # --- scored cell ---
            acc   = cell["accuracy"]
            std   = cell["std"]
            n_img = cell["n_images"]
            n_grp = cell["n_groups"]
            lo    = max(0.0, acc - 2 * std)
            hi    = min(1.0, acc + 2 * std)

            z[i, j] = acc

            lines = [
                f"<b>{loc}</b>  [{cam}]",
                f"Species: <b>{SPECIES_LABELS[sp]}</b>",
                "─────────────────────",
                f"Accuracy (5-seed mean): <b>{acc:.1%}</b>",
                f"Seed std:  ±{std:.1%}",
                f"Est. range (mean±2σ):  [{lo:.0%} – {hi:.0%}]",
                "─────────────────────",
                f"Images at location×species: {n_img}",
                f"Query groups:  {n_grp}",
            ]

            if is_pb:
                rnd_acc = cell.get("accuracy_rnd")
                rnd_std = cell.get("std_rnd", 0.0)
                if rnd_acc is not None:
                    delta   = acc - rnd_acc
                    sign    = "+" if delta >= 0 else ""
                    rnd_lo  = max(0.0, rnd_acc - 2 * rnd_std)
                    rnd_hi  = min(1.0, rnd_acc + 2 * rnd_std)
                    lines += [
                        "─────────────────────",
                        f"Random-k:  {rnd_acc:.1%} ± {rnd_std:.1%}",
                        f"  range:  [{rnd_lo:.0%} – {rnd_hi:.0%}]",
                        f"Delta (PB - rnd):  <b>{sign}{delta:.1%}</b>",
                    ]

            lines += [
                "─────────────────────",
                f"Fold overall (PB):  {overall:.1%} ± {overall_std:.1%}",
            ]
            if is_pb and overall_rnd is not None:
                lines.append(f"Fold overall (rnd):  {overall_rnd:.1%} ± {overall_rnd_std:.1%}")
            lines.append(f"Per-seed fold acc:  {seed_str}")

            text[i, j] = "<br>".join(lines)

    return z, text


# ── Y-axis labels (location + camera badge) ───────────────────────────────────

def make_ylabels(locs, loc_meta):
    labels = []
    for loc in locs:
        cam = loc_meta[loc]["camera"]
        badge = "📷" if cam == "phone" else "🔬" if cam == "rpi" else "?"
        labels.append(f"{loc}  {badge}")
    return labels


# ── Main figure builder ────────────────────────────────────────────────────────

def build_figure():
    # --- load data ---
    locs_lolo, meta_lolo, cells_lolo = load_lolo(LOLO_JSON)
    locs_j1,   meta_j1,  cells_j1,  j1 = load_pb(PB_J1)
    locs_j5,   meta_j5,  cells_j5,  j5 = load_pb(PB_J5)
    locs_j10,  meta_j10, cells_j10, j10 = load_pb(PB_J10)

    # All experiments share the same location list (37 locations)
    # Use LOLO's sorted list as canonical; PB should match
    locs = locs_lolo

    # --- build matrices ---
    z_lolo, t_lolo = build_matrices(locs, meta_lolo, cells_lolo, is_pb=False)
    z_j1,   t_j1   = build_matrices(locs, meta_j1,   cells_j1,   is_pb=True)
    z_j5,   t_j5   = build_matrices(locs, meta_j5,   cells_j5,   is_pb=True)
    z_j10,  t_j10  = build_matrices(locs, meta_j10,  cells_j10,  is_pb=True)

    ylabels = make_ylabels(locs, meta_lolo)
    xlabels = [SPECIES_LABELS[s] for s in SPECIES_ORDER]

    # Colorscale: grey for NaN (handled via layout paper_bgcolor), red-yellow-green for 0-100%
    colorscale = [
        [0.00, "#d73027"],   # 0%   – deep red
        [0.25, "#f46d43"],   # 25%  – orange-red
        [0.50, "#fdae61"],   # 50%  – orange
        [0.65, "#fee08b"],   # 65%  – yellow
        [0.75, "#d9ef8b"],   # 75%  – yellow-green
        [0.90, "#91cf60"],   # 90%  – green
        [1.00, "#1a9850"],   # 100% – deep green
    ]

    common_hm = dict(
        x           = xlabels,
        colorscale  = colorscale,
        zmin        = 0,
        zmax        = 1,
        colorbar    = dict(
            title       = "Accuracy",
            tickformat  = ".0%",
            thickness   = 18,
            len         = 0.6,
            x           = 1.01,
        ),
        hoverinfo   = "text",
        xgap        = 2,
        ygap        = 2,
    )

    datasets = [
        ("Plain LOLO  (k=50, q=10, 5-seed)", z_lolo, t_lolo),
        (f"Part-Balanced J{j1}  (k={j1*4},  5-seed)", z_j1, t_j1),
        (f"Part-Balanced J{j5}  (k={j5*4},  5-seed)", z_j5, t_j5),
        (f"Part-Balanced J{j10}  (k={j10*4}, 5-seed)", z_j10, t_j10),
    ]

    # Create one trace per dataset; only the first is visible initially
    traces = []
    for idx, (title, z, t) in enumerate(datasets):
        traces.append(go.Heatmap(
            **common_hm,
            y       = ylabels,
            z       = z.tolist(),
            text    = t.tolist(),
            name    = title,
            visible = (idx == 0),
        ))

    fig = go.Figure(data=traces)

    # --- updatemenus: one button per dataset ---
    buttons = []
    for idx, (title, _, _) in enumerate(datasets):
        visibility = [i == idx for i in range(len(datasets))]
        buttons.append(dict(
            label  = title,
            method = "update",
            args   = [
                {"visible": visibility},
                {"title": f"<b>LOLO Heatmap</b>  —  {title}"},
            ],
        ))

    fig.update_layout(
        title = dict(
            text     = f"<b>LOLO Heatmap</b>  —  {datasets[0][0]}",
            font     = dict(size=16),
            x        = 0.01,
        ),
        updatemenus=[dict(
            type       = "buttons",
            direction  = "right",
            x          = 0.0,
            y          = 1.08,
            xanchor    = "left",
            yanchor    = "top",
            showactive = True,
            buttons    = buttons,
            bgcolor    = "#f0f0f0",
            bordercolor= "#aaaaaa",
            font       = dict(size=12),
        )],
        xaxis = dict(
            title      = "Species",
            side       = "top",
            tickangle  = 0,
            tickfont   = dict(size=12),
            fixedrange = True,
        ),
        yaxis = dict(
            title      = "Location",
            autorange  = "reversed",   # top-to-bottom alphabetical
            tickfont   = dict(size=10),
            fixedrange = True,
        ),
        width      = 980,
        height     = 1100,
        margin     = dict(l=240, r=80, t=120, b=40),
        paper_bgcolor = "#ffffff",
        plot_bgcolor  = "#e8e8e8",   # grey background shows NaN cells clearly
        font       = dict(family="Arial, sans-serif"),
        hoverlabel = dict(
            bgcolor    = "white",
            bordercolor= "#888",
            font_size  = 12,
            font_family= "monospace",
            align      = "left",
        ),
    )

    # Annotation legend for camera badges
    fig.add_annotation(
        text       = "📷 = phone camera   🔬 = RPi camera",
        xref       = "paper", yref = "paper",
        x          = 0.0, y = -0.02,
        showarrow  = False,
        font       = dict(size=11, color="#555"),
        align      = "left",
    )

    out_path = OUT_DIR / "lolo_heatmap.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    build_figure()
