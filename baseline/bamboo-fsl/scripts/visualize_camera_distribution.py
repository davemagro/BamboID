"""
Interactive Camera Distribution Visualization for the BamboID dataset.
Built with Plotly — opens in the browser and saves as a standalone HTML file.

Usage (from project root):
    python baseline/bamboo-fsl/scripts/visualize_camera_distribution.py

Reads  : C:/Users/user/Desktop/data/annotated.json
Saves  : baseline/bamboo-fsl/results/figures/camera_distribution.html
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import plotly.colors as pc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
FSL_DIR    = SCRIPT_DIR.parent
JSON_PATH  = FSL_DIR / "results" / "annotated.json"
OUT_DIR    = FSL_DIR / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Data loading ──────────────────────────────────────────────────────────────
def resolve_camera(task: dict) -> str:
    for ann in task.get("annotations", []):
        if ann.get("was_cancelled"):
            continue
        for r in ann.get("result", []):
            if r.get("from_name") == "camera":
                choices = r.get("value", {}).get("choices", [])
                if choices:
                    return choices[0]
    return task["data"].get("camera_prefill", "unknown")


print(f"Loading {JSON_PATH} ...")
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"  {len(data):,} tasks loaded.")

location_counts: Counter = Counter()
camera_counts:   Counter = Counter()
species_counts:  Counter = Counter()
cam_species:     dict    = defaultdict(Counter)
loc_camera:      dict    = defaultdict(Counter)
cam_species_loc: dict    = defaultdict(lambda: defaultdict(Counter))  # cam->sp->loc->n

for task in data:
    d   = task["data"]
    loc = d.get("location", "unknown")
    sp  = d.get("species",  "unknown")
    cam = resolve_camera(task)

    location_counts[loc] += 1
    camera_counts[cam]   += 1
    species_counts[sp]   += 1
    cam_species[cam][sp] += 1
    loc_camera[loc][cam] += 1
    cam_species_loc[cam][sp][loc] += 1

# Derive species -> location totals (across all cameras)
species_loc: dict = defaultdict(Counter)
for cam, sp_dict in cam_species_loc.items():
    for sp, loc_dict in sp_dict.items():
        for loc, cnt in loc_dict.items():
            species_loc[sp][loc] += cnt

locs_sorted = [l for l, _ in location_counts.most_common()]
all_cameras = [c for c, _ in camera_counts.most_common()]
all_species = sorted(species_counts.keys())

# ── Summary statistics ────────────────────────────────────────────────────────
total_images     = sum(location_counts.values())

# Per-location
cams_per_loc     = [sum(1 for c in all_cameras if loc_camera[loc].get(c, 0) > 0)  for loc in locs_sorted]
sps_per_loc      = [sum(1 for s in all_species if species_loc[s].get(loc, 0) > 0) for loc in locs_sorted]
avg_imgs_per_loc = total_images / len(locs_sorted)
avg_cams_per_loc = sum(cams_per_loc) / len(locs_sorted)
avg_sps_per_loc  = sum(sps_per_loc)  / len(locs_sorted)

# Per-camera
locs_per_cam     = [sum(1 for l in locs_sorted if loc_camera[l].get(c, 0) > 0) for c in all_cameras]
sps_per_cam      = [len(cam_species[c])                                          for c in all_cameras]
avg_locs_per_cam = sum(locs_per_cam) / len(all_cameras)
avg_sps_per_cam  = sum(sps_per_cam)  / len(all_cameras)

# Per-species
locs_per_sp      = [len(species_loc[s])                                                for s in all_species]
cams_per_sp      = [sum(1 for c in all_cameras if cam_species[c].get(s, 0) > 0)        for s in all_species]
avg_locs_per_sp  = sum(locs_per_sp) / len(all_species)
avg_cams_per_sp  = sum(cams_per_sp) / len(all_species)

# Per-panel species orderings (sorted by the breakdown attribute, high→low)
species_by_cam_count = [s for s, _ in sorted(zip(all_species, cams_per_sp), key=lambda x: -x[1])]
species_by_loc_count = [s for s, _ in sorted(zip(all_species, locs_per_sp), key=lambda x: -x[1])]

# ── Palettes ──────────────────────────────────────────────────────────────────
CAMERA_COLORS = {
    "iphone_12":    "#4e9af1",
    "rpicam_3":     "#2ecc71",
    "redminote_13": "#e67e22",
    "galaxy_a05s":  "#9b59b6",
    "unknown":      "#7f8c8d",
}
CAMERA_LABELS = {
    "iphone_12":    "iPhone 12",
    "rpicam_3":     "RPi Cam 3",
    "redminote_13": "Redmi Note 13",
    "galaxy_a05s":  "Galaxy A05s",
    "unknown":      "Unknown",
}
SPECIES_COLORS = {
    "bagacay":                        "#2ecc71",
    "bangto":                         "#4e9af1",
    "bayug":                          "#9b59b6",
    "bolo":                           "#e67e22",
    "botong":                         "#1abc9c",
    "budha":                          "#c0392b",
    "chinese-bamboo":                 "#e74c3c",
    "golden-bamboo":                  "#f1c40f",
    "green-tiring":                   "#27ae60",
    "tinik":                          "#d35400",
    "unknown-species-1":              "#bdc3c7",
    "unknown-species-3":              "#95a5a6",
    "yellow-tiring":                  "#f39c12",
}
SPECIES_LABELS = {
    "bagacay":                        "Bagacay",
    "bangto":                         "Bangto",
    "bayug":                          "Bayug",
    "bolo":                           "Bolo",
    "botong":                         "Botong",
    "budha":                          "Budha",
    "chinese-bamboo":                 "Chinese Bamboo",
    "golden-bamboo":                  "Golden Bamboo",
    "green-tiring":                   "Green Tiring",
    "tinik":                          "Tinik",
    "unknown-species-1":              "Unknown sp. 1",
    "unknown-species-3":              "Unknown sp. 3",
    "yellow-tiring":                  "Yellow Tiring",
}

def fmt_loc(s: str) -> str:
    return s.replace("-", " ").title()

# Location colour palette — 37 locations; combine two qualitative sequences
_loc_palette = pc.qualitative.Dark24 + pc.qualitative.Light24  # 48 colours
LOCATION_COLORS = {
    loc: _loc_palette[i % len(_loc_palette)]
    for i, loc in enumerate(locs_sorted)
}

# ── Layout ────────────────────────────────────────────────────────────────────
fig = make_subplots(
    rows=4, cols=2,
    row_heights=[0.27, 0.20, 0.27, 0.26],
    column_widths=[0.6, 0.4],
    specs=[
        [{"colspan": 2, "type": "xy"}, None],
        [{"type": "xy"},               {"type": "domain"}],
        [{"colspan": 2, "type": "xy"}, None],
        [{"colspan": 2, "type": "xy"}, None],
    ],
    subplot_titles=(
        f"Images per Collection Site  "
        f"(n={total_images:,} | {len(locs_sorted)} sites | {len(all_cameras)} cameras)",
        "Species Breakdown per Camera",
        "Camera Share",
        "Camera Breakdown per Species",
        "Location Breakdown per Species",
    ),
    vertical_spacing=0.08,
    horizontal_spacing=0.10,
)

# ═══════════════════════════════════════════════════════════════════════════════
# Panel 1 — Stacked bar: images per location, coloured by camera
# ═══════════════════════════════════════════════════════════════════════════════
loc_labels = [fmt_loc(l) for l in locs_sorted]

for cam in all_cameras:
    vals = [loc_camera[loc].get(cam, 0) for loc in locs_sorted]
    # Build hover: show camera, count, % of site total
    hover = [
        f"<b>{fmt_loc(loc)}</b><br>"
        f"Camera: {CAMERA_LABELS.get(cam, cam)}<br>"
        f"Images: {v:,}<br>"
        f"Site total: {location_counts[loc]:,}"
        for loc, v in zip(locs_sorted, vals)
    ]
    fig.add_trace(
        go.Bar(
            name=CAMERA_LABELS.get(cam, cam),
            x=loc_labels,
            y=vals,
            marker_color=CAMERA_COLORS.get(cam, "#888"),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover,
            legendgroup="cameras",
            legendgrouptitle_text="Camera",
        ),
        row=1, col=1,
    )

fig.update_layout(barmode="stack")

# ═══════════════════════════════════════════════════════════════════════════════
# Panel 2 — Stacked bar: species per camera
# ═══════════════════════════════════════════════════════════════════════════════
cam_labels = [CAMERA_LABELS.get(c, c) for c in all_cameras]

for sp in all_species:
    vals2 = [cam_species[cam].get(sp, 0) for cam in all_cameras]
    hover2 = []
    for cam, v in zip(all_cameras, vals2):
        loc_breakdown = cam_species_loc[cam][sp]
        if loc_breakdown:
            loc_lines = "<br>".join(
                f"&nbsp;&nbsp;{fmt_loc(loc)}: {cnt}"
                for loc, cnt in sorted(loc_breakdown.items(), key=lambda x: -x[1])
            )
            loc_section = f"<br><b>Locations:</b><br>{loc_lines}"
        else:
            loc_section = ""
        hover2.append(
            f"<b>{CAMERA_LABELS.get(cam, cam)}</b><br>"
            f"Species: <b>{SPECIES_LABELS.get(sp, sp)}</b><br>"
            f"Images: {v:,}  /  Camera total: {camera_counts[cam]:,}"
            f"{loc_section}"
        )
    fig.add_trace(
        go.Bar(
            name=SPECIES_LABELS.get(sp, sp),
            x=cam_labels,
            y=vals2,
            marker_color=SPECIES_COLORS.get(sp, "#888"),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover2,
            legendgroup="species",
            legendgrouptitle_text="Species",
            showlegend=True,
        ),
        row=2, col=1,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# Panel 3 — Donut pie: camera share
# ═══════════════════════════════════════════════════════════════════════════════
pie_labels = [CAMERA_LABELS.get(c, c) for c in all_cameras]
pie_values = [camera_counts[c] for c in all_cameras]
pie_colors = [CAMERA_COLORS.get(c, "#888") for c in all_cameras]
pie_hover  = [
    f"<b>{CAMERA_LABELS.get(c, c)}</b><br>"
    f"Images: {camera_counts[c]:,}<br>"
    f"Share: {camera_counts[c]/total_images*100:.1f}%"
    for c in all_cameras
]

fig.add_trace(
    go.Pie(
        labels=pie_labels,
        values=pie_values,
        marker_colors=pie_colors,
        hole=0.52,
        hovertemplate="%{customdata}<extra></extra>",
        customdata=pie_hover,
        textinfo="percent",
        textfont_size=12,
        legendgroup="cameras",
        showlegend=False,
    ),
    row=2, col=2,
)

# Donut centre annotation
fig.add_annotation(
    text=f"<b>{total_images:,}</b><br>images",
    x=0.81, y=0.18,
    xref="paper", yref="paper",
    showarrow=False,
    font=dict(size=13, color="#e0e0e0"),
    align="center",
)

# ═══════════════════════════════════════════════════════════════════════════════
# Panel 4 — Stacked bar: camera breakdown per species
#   X-axis ordered by number of distinct cameras per species (high→low)
# ═══════════════════════════════════════════════════════════════════════════════
sp_labels4 = [SPECIES_LABELS.get(s, s) for s in species_by_cam_count]

for cam in all_cameras:
    vals4 = [cam_species[cam].get(sp, 0) for sp in species_by_cam_count]
    hover4 = []
    for sp, v in zip(species_by_cam_count, vals4):
        loc_breakdown = cam_species_loc[cam][sp]
        if loc_breakdown:
            loc_lines = "<br>".join(
                f"&nbsp;&nbsp;{fmt_loc(loc)}: {cnt}"
                for loc, cnt in sorted(loc_breakdown.items(), key=lambda x: -x[1])
            )
            loc_section = f"<br><b>Locations:</b><br>{loc_lines}"
        else:
            loc_section = ""
        hover4.append(
            f"<b>{SPECIES_LABELS.get(sp, sp)}</b><br>"
            f"Camera: <b>{CAMERA_LABELS.get(cam, cam)}</b><br>"
            f"Images: {v:,}  /  Species total: {species_counts[sp]:,}"
            f"{loc_section}"
        )
    fig.add_trace(
        go.Bar(
            name=CAMERA_LABELS.get(cam, cam),
            x=sp_labels4,
            y=vals4,
            marker_color=CAMERA_COLORS.get(cam, "#888"),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover4,
            legendgroup="cameras",
            showlegend=False,       # already shown in Panel 1 legend
        ),
        row=3, col=1,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# Panel 5 — Stacked bar: location breakdown per species
#   X-axis ordered by number of distinct locations per species (high→low)
# ═══════════════════════════════════════════════════════════════════════════════
sp_labels5 = [SPECIES_LABELS.get(s, s) for s in species_by_loc_count]

for loc in locs_sorted:
    vals5 = [species_loc[sp].get(loc, 0) for sp in species_by_loc_count]
    if sum(vals5) == 0:
        continue
    hover5 = []
    for sp, v in zip(species_by_loc_count, vals5):
        cam_breakdown = [
            (cam, cam_species_loc[cam][sp].get(loc, 0))
            for cam in all_cameras
            if cam_species_loc[cam][sp].get(loc, 0) > 0
        ]
        if cam_breakdown:
            cam_lines = "<br>".join(
                f"&nbsp;&nbsp;{CAMERA_LABELS.get(cam, cam)}: {cnt}"
                for cam, cnt in sorted(cam_breakdown, key=lambda x: -x[1])
            )
            cam_section = f"<br><b>Cameras:</b><br>{cam_lines}"
        else:
            cam_section = ""
        hover5.append(
            f"<b>{SPECIES_LABELS.get(sp, sp)}</b><br>"
            f"Location: <b>{fmt_loc(loc)}</b><br>"
            f"Images: {v:,}  /  Species total: {species_counts[sp]:,}"
            f"{cam_section}"
        )
    fig.add_trace(
        go.Bar(
            name=fmt_loc(loc),
            x=sp_labels5,
            y=vals5,
            marker_color=LOCATION_COLORS[loc],
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover5,
            legendgroup="locations",
            legendgrouptitle_text="Location",
            showlegend=True,
        ),
        row=4, col=1,
    )

# ── Global styling ────────────────────────────────────────────────────────────
DARK_BG   = "#1a1a2e"
PANEL_BG  = "#16213e"
TEXT_COL  = "#e0e0e0"
GRID_COL  = "#2a2a4a"

fig.update_layout(
    title=dict(
        text="BamboID Dataset  —  Camera Distribution",
        font=dict(size=20, color=TEXT_COL),
        x=0.5, xanchor="center",
        y=0.98,
    ),
    paper_bgcolor=DARK_BG,
    plot_bgcolor=PANEL_BG,
    font=dict(color=TEXT_COL, family="Inter, Arial, sans-serif"),
    legend=dict(
        bgcolor="rgba(22,33,62,0.8)",
        bordercolor=GRID_COL,
        borderwidth=1,
        font=dict(size=10),
        tracegroupgap=18,
        x=1.01, y=1,
    ),
    height=1450,
    margin=dict(l=60, r=200, t=80, b=20),
    hoverlabel=dict(
        bgcolor=PANEL_BG,
        bordercolor=GRID_COL,
        font_size=12,
        font_color=TEXT_COL,
    ),
)

# Axis styling for xy panels
for axis in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
    fig.update_layout(**{
        axis: dict(
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=TEXT_COL),
            title_font=dict(color=TEXT_COL),
        )
    })

fig.update_xaxes(
    tickangle=-38,
    row=1, col=1,
)
fig.update_yaxes(
    title_text="Number of Images",
    row=1, col=1,
)
fig.update_yaxes(
    title_text="Number of Images",
    row=2, col=1,
)
fig.update_yaxes(
    title_text="Number of Images",
    row=3, col=1,
)
fig.update_yaxes(
    title_text="Number of Images",
    row=4, col=1,
)

# Subplot title colour
for ann in fig.layout.annotations:
    ann.font.color = TEXT_COL
    ann.font.size  = 12

# ── Summary stat annotations ─────────────────────────────────────────────────
STAT_STYLE = dict(
    showarrow=False,
    font=dict(size=10, color="#a0aec0"),
    bgcolor="rgba(22,33,62,0.75)",
    bordercolor="#2a2a4a",
    borderwidth=1,
    borderpad=5,
    xanchor="right",
    yanchor="top",
    align="right",
)

img_counts   = list(location_counts.values())
def _r(vals): return f"{min(vals)}–{max(vals)}"

# Panel 1 — per-location stats
fig.add_annotation(
    text=(
        f"Avg images / site: <b>{avg_imgs_per_loc:.0f}</b>  <span style='color:#718096'>({_r(img_counts)})</span><br>"
        f"Avg cameras / site: <b>{avg_cams_per_loc:.1f}</b>  <span style='color:#718096'>({_r(cams_per_loc)})</span><br>"
        f"Avg species / site: <b>{avg_sps_per_loc:.1f}</b>  <span style='color:#718096'>({_r(sps_per_loc)})</span>"
    ),
    xref="x domain", yref="y domain",
    x=1.0, y=1.0,
    row=1, col=1,
    **STAT_STYLE,
)

# Panel 2 — per-camera stats
fig.add_annotation(
    text=(
        f"Avg sites / camera: <b>{avg_locs_per_cam:.1f}</b>  <span style='color:#718096'>({_r(locs_per_cam)})</span><br>"
        f"Avg species / camera: <b>{avg_sps_per_cam:.1f}</b>  <span style='color:#718096'>({_r(sps_per_cam)})</span>"
    ),
    xref="x2 domain", yref="y2 domain",
    x=1.0, y=1.0,
    **STAT_STYLE,
)

# Panel 4 — per-species/camera stats
fig.add_annotation(
    text=(
        f"Avg cameras / species: <b>{avg_cams_per_sp:.1f}</b>  <span style='color:#718096'>({_r(cams_per_sp)})</span><br>"
        f"Avg sites / camera: <b>{avg_locs_per_cam:.1f}</b>  <span style='color:#718096'>({_r(locs_per_cam)})</span>"
    ),
    xref="x3 domain", yref="y3 domain",
    x=1.0, y=1.0,
    **STAT_STYLE,
)

# Panel 5 — per-species/location stats
fig.add_annotation(
    text=(
        f"Avg sites / species: <b>{avg_locs_per_sp:.1f}</b>  <span style='color:#718096'>({_r(locs_per_sp)})</span><br>"
        f"Avg species / site: <b>{avg_sps_per_loc:.1f}</b>  <span style='color:#718096'>({_r(sps_per_loc)})</span>"
    ),
    xref="x4 domain", yref="y4 domain",
    x=1.0, y=1.0,
    **STAT_STYLE,
)

# ── Save & open ───────────────────────────────────────────────────────────────
out_path = OUT_DIR / "camera_distribution.html"
fig.write_html(str(out_path), include_plotlyjs="cdn")
print(f"Saved to: {out_path}")
fig.show()
