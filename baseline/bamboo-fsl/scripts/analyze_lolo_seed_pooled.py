"""
analyze_lolo_seed_pooled.py
===========================

Post-hoc analysis of a (multi-seed, clean-profile) LOLO results JSON that
separates the two senses of "mean accuracy" the gallery-seed design produces:

    POOLED   = sum(n_correct) / sum(n_groups)  over the chosen scope, pooling
               every fold and every gallery seed together. Group/image-weighted,
               a single point estimate.

    SEED     = for each gallery seed compute that seed's accuracy over the scope,
               then report mean +/- std across the seeds. Isolates gallery-draw
               (support-set) stability.

    FOLD     = (bonus) for each location compute the seed-averaged accuracy, then
               report mean +/- std across locations. Equal weight per location,
               so it is the mean that actually *diverges* from POOLED for
               location-imbalanced species. Isolates cross-site robustness.

Note: because the query groups are fixed across gallery seeds (only the gallery
draw varies, so n_groups is constant), the POOLED mean and the SEED mean are
numerically identical. The seed dimension's real contribution is the +/- std.

Outputs:
  * console tables: per-species and per-fold, all three aggregations
  * an HTML figure for one species (default: bangto) x location, showing the
    pooled vs seed-mean per location AND the full 20-seed x location grid so the
    gallery-draw instability is directly visible.

Reads a self-contained lolo_results.json (the per-species `per_seed` field added
to eval_lolo.py). Does NOT touch annotated.json or the dataset.

Usage:
  python scripts/analyze_lolo_seed_pooled.py                 # newest run, bangto
  python scripts/analyze_lolo_seed_pooled.py --experiment eval_lolo_dinov3_vits_lp_20seed_clean_k20
  python scripts/analyze_lolo_seed_pooled.py --species chinese-bamboo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ----------------------------------------------------------------------------
# Schema handling
# ----------------------------------------------------------------------------
# Two result schemas are supported:
#   plain LOLO (eval_lolo.py):            summaries_by_profile[<profile>]   ; per_location[loc].per_profile[<profile>]
#   part-balanced (eval_lolo_part...py):  summaries[<branch>]               ; per_location[loc][<branch>]
# A "profile" here means a camera profile (clean/low_quality) OR a PB branch
# (part_balanced/random_k). The accessors below hide the difference.

def _detect(data: dict, requested: Optional[str]):
    """Return (schema, profile, available_profiles)."""
    if "summaries_by_profile" in data:
        schema = "by_profile"
        avail = list(data["summaries_by_profile"].keys())
        default = "clean" if "clean" in avail else avail[0]
    elif "summaries" in data:
        schema = "branch"
        avail = list(data["summaries"].keys())
        default = "part_balanced" if "part_balanced" in avail else avail[0]
    else:
        raise ValueError("unrecognised results schema (no summaries / summaries_by_profile)")
    prof = requested or default
    if prof not in avail:
        raise ValueError(f"profile/branch '{prof}' not found; available: {avail}")
    return schema, prof, avail


def _fold_branch(ld: dict, schema: str, profile: str) -> Optional[dict]:
    if schema == "by_profile":
        return ld.get("per_profile", {}).get(profile)
    return ld.get(profile)


def _summary(data: dict, schema: str, profile: str) -> dict:
    return (data["summaries_by_profile"] if schema == "by_profile" else data["summaries"])[profile]


def _class_names(data: dict) -> List[str]:
    # plain LOLO stores it top-level; part-balanced nests it under "dataset"
    return data.get("class_names") or data["dataset"]["class_names"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_results(experiment: Optional[str], results: Optional[str]) -> Path:
    if results:
        return Path(results)
    root = _project_root() / "results"
    result_filenames = (
        "lolo_results.json",       # plain LOLO
        "lolo_pb_results.json",    # part-balanced
        "lolo_pbpb_results.json",  # part-balanced gallery + part-balanced query
    )
    if experiment:
        for fname in result_filenames:
            p = root / experiment / fname
            if p.exists():
                return p
        return root / experiment / "lolo_results.json"
    # newest of any schema
    cands = sorted(
        [p for fname in result_filenames for p in root.glob(f"*/{fname}")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        raise FileNotFoundError("no */lolo_results.json or */lolo_pb_results.json under results/")
    return cands[0]


# ----------------------------------------------------------------------------
# Per-(fold, species) record extraction
# ----------------------------------------------------------------------------
class Cell:
    """One (location, species) cell: per-seed accuracies + n_correct, fixed n_groups."""

    __slots__ = ("loc", "species", "n_groups", "seed_acc", "seed_correct", "seeds",
                 "n_images", "gallery_info", "query_info")

    def __init__(self, loc, species, n_groups, seeds, seed_acc, seed_correct,
                 n_images=None, gallery_info=None, query_info=None):
        self.loc = loc
        self.species = species
        self.n_groups = n_groups
        self.seeds = seeds
        self.seed_acc = np.asarray(seed_acc, dtype=float)
        self.seed_correct = np.asarray(seed_correct, dtype=float)
        self.n_images = n_images
        self.gallery_info = gallery_info or {}
        self.query_info = query_info or {}


def _extract_cells(data: dict, schema: str, profile: str) -> List[Cell]:
    cells: List[Cell] = []
    for loc, ld in data["per_location"].items():
        pp = _fold_branch(ld, schema, profile)
        if not pp:
            continue
        gallery_audit = ld.get("gallery_audit", {})
        gallery_comp = ld.get("gallery_composition", {})
        query_comp = ld.get("query_composition", {})   # {species: {part: count}}
        for sp_name, sp in pp.get("per_species", {}).items():
            if not isinstance(sp, dict) or sp.get("skipped"):
                continue
            ps = sp.get("per_seed")
            n_groups = sp.get("n_groups")
            n_images = sp.get("n_images")
            if schema == "by_profile":
                ga = gallery_audit.get(sp_name, {})
                gallery_info = {
                    "n_gallery": ga.get("n_total"),
                    "n_gallery_locs": ga.get("n_gallery_locations"),
                }
            else:
                gc = gallery_comp.get(sp_name, {})
                gallery_info = dict(gc)
            if ps:  # multi-seed: use raw per-seed values
                seeds = [d["seed"] for d in ps]
                accs = [d["accuracy"] for d in ps]
                corr = [d["n_correct"] for d in ps]
            else:  # single-seed run: degenerate, one "seed"
                seeds = [data.get("gallery_seeds", [0])[0]]
                accs = [sp["accuracy"]]
                corr = [sp.get("n_correct", sp["accuracy"] * (n_groups or 0))]
            cells.append(Cell(loc, sp_name, n_groups, seeds, accs, corr,
                              n_images=n_images, gallery_info=gallery_info,
                              query_info=query_comp.get(sp_name, {})))
    return cells


# ----------------------------------------------------------------------------
# Aggregations
# ----------------------------------------------------------------------------
def _pooled(cells: List[Cell]) -> Optional[float]:
    nc = sum(c.seed_correct.sum() for c in cells)
    ng = sum(c.n_groups * len(c.seeds) for c in cells)
    return nc / ng if ng else None


def _seed_mean_std(cells: List[Cell], seed_order: List[int]) -> tuple:
    """Mean +/- std across seeds, where each seed pools the cells (group-weighted within seed)."""
    if not cells:
        return None, None
    per_seed_acc = []
    for si in range(len(seed_order)):
        nc = sum(c.seed_correct[si] for c in cells)
        ng = sum(c.n_groups for c in cells)
        per_seed_acc.append(nc / ng if ng else np.nan)
    a = np.asarray(per_seed_acc, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return None, None
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def _fold_macro(cells: List[Cell]) -> tuple:
    """Mean +/- std across locations of each location's seed-averaged accuracy."""
    if not cells:
        return None, None, 0
    fold_acc = [float(c.seed_acc.mean()) for c in cells]
    a = np.asarray(fold_acc, dtype=float)
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return float(a.mean()), std, a.size


def _seed_order(data: dict, cells: List[Cell]) -> List[int]:
    if data.get("gallery_seeds"):
        return list(data["gallery_seeds"])
    return cells[0].seeds if cells else []


# ----------------------------------------------------------------------------
# Console reports
# ----------------------------------------------------------------------------
def _fmt(v, mult=100, nd=1):
    return "   n/a" if v is None else f"{v * mult:5.{nd}f}"


def report_per_species(cells: List[Cell], seed_order: List[int], class_names: List[str],
                       prof_label: str = "clean") -> None:
    by_sp: Dict[str, List[Cell]] = {}
    for c in cells:
        by_sp.setdefault(c.species, []).append(c)

    print("\n" + "=" * 92)
    print(f"PER-SPECIES  ({prof_label})")
    print("=" * 92)
    print(f"{'species':18s} {'folds':>5}  {'POOLED':>7}  {'SEED mean':>9} {'+/-std':>7}  "
          f"{'FOLD mean':>9} {'+/-std':>7}")
    print("-" * 92)
    rows = []
    for sp, cs in by_sp.items():
        pooled = _pooled(cs)
        smean, sstd = _seed_mean_std(cs, seed_order)
        fmean, fstd, nf = _fold_macro(cs)
        rows.append((sp, nf, pooled, smean, sstd, fmean, fstd))
    for sp, nf, pooled, smean, sstd, fmean, fstd in sorted(rows, key=lambda r: (r[2] is None, r[2] or 0)):
        print(f"{sp:18s} {nf:>5}  {_fmt(pooled)}%  {_fmt(smean)}% {_fmt(sstd)}  "
              f"{_fmt(fmean)}% {_fmt(fstd)}")
    print("-" * 92)
    print("POOLED == SEED mean by construction (n_groups fixed across seeds); "
          "SEED +/-std = gallery stability.")
    print("FOLD mean = equal weight per location (diverges from POOLED for "
          "location-imbalanced species).")


def report_per_fold(cells: List[Cell], seed_order: List[int], prof_label: str = "clean") -> None:
    by_loc: Dict[str, List[Cell]] = {}
    for c in cells:
        by_loc.setdefault(c.loc, []).append(c)

    print("\n" + "=" * 78)
    print(f"PER-FOLD / LOCATION  ({prof_label})")
    print("=" * 78)
    print(f"{'location':40s} {'POOLED':>7}  {'SEED mean':>9} {'+/-std':>7}")
    print("-" * 78)
    rows = []
    for loc, cs in by_loc.items():
        pooled = _pooled(cs)
        smean, sstd = _seed_mean_std(cs, seed_order)
        rows.append((loc, pooled, smean, sstd))
    for loc, pooled, smean, sstd in sorted(rows, key=lambda r: (r[1] is None, r[1] or 0)):
        print(f"{loc:40s} {_fmt(pooled)}%  {_fmt(smean)}% {_fmt(sstd)}")
    print("-" * 78)
    print("POOLED == SEED mean per fold (n_groups fixed across seeds); "
          "SEED +/-std = gallery stability across the 20 draws.")


# ----------------------------------------------------------------------------
# Aggregation helpers reused by the figures
# ----------------------------------------------------------------------------
def _species_aggregates(cells: List[Cell], seed_order: List[int]):
    """Return dict species -> (pooled, seed_mean, seed_std, fold_mean, fold_std, n_folds)."""
    by_sp: Dict[str, List[Cell]] = {}
    for c in cells:
        by_sp.setdefault(c.species, []).append(c)
    out = {}
    for sp, cs in by_sp.items():
        pooled = _pooled(cs)
        smean, sstd = _seed_mean_std(cs, seed_order)
        fmean, fstd, nf = _fold_macro(cs)
        out[sp] = (pooled, smean, sstd, fmean, fstd, nf)
    return out


def _order_from_cells(cells: List[Cell], seed_order: List[int]):
    """Worst-first (species, location) ordering by pooled accuracy.

    Used to derive a *shared* axis ordering from a single reference run so that
    grids from different experiments (plain LOLO vs part-balanced) line up cell
    for cell. Returns ``(species_order, loc_order)`` — both lists, ascending in
    pooled accuracy (worst sites/species first).
    """
    sp_agg = _species_aggregates(cells, seed_order)
    species = sorted(sp_agg, key=lambda s: (sp_agg[s][0] is None, sp_agg[s][0] or 0))
    locs = sorted({c.loc for c in cells})
    loc_pool: Dict[str, float] = {}
    for loc in locs:
        lc = [c for c in cells if c.loc == loc]
        loc_pool[loc] = _pooled(lc) or 0.0
    locs.sort(key=lambda l: loc_pool[l])
    return species, locs


def _apply_order(present: List[str], order: Optional[List[str]],
                 fallback_sort_key) -> List[str]:
    """Reorder ``present`` to match ``order`` (extras appended alphabetically).

    If ``order`` is None, sort ``present`` by ``fallback_sort_key`` instead (the
    figure's own worst-first ordering). Keys in ``order`` but absent from
    ``present`` are dropped; keys present but not in ``order`` are appended
    alphabetically so nothing is ever lost.
    """
    if order is None:
        return sorted(present, key=fallback_sort_key)
    present_set = set(present)
    head = [k for k in order if k in present_set]
    tail = sorted(present_set - set(order))
    return head + tail


# ----------------------------------------------------------------------------
# FIGURE 1: accuracy x species  (bar chart)
# ----------------------------------------------------------------------------
def fig_species_accuracy(cells: List[Cell], seed_order: List[int], exp_name: str,
                         prof_label: str = "clean",
                         species_order: Optional[List[str]] = None):
    import plotly.graph_objects as go

    agg = _species_aggregates(cells, seed_order)
    # Shared order (cross-experiment comparison) if given, else worst-first by pooled.
    species = _apply_order(
        list(agg), species_order,
        fallback_sort_key=lambda s: (agg[s][0] is None, agg[s][0] or 0),
    )
    pooled = [agg[s][0] * 100 if agg[s][0] is not None else None for s in species]
    smean = [agg[s][1] * 100 if agg[s][1] is not None else None for s in species]
    sstd = [agg[s][2] * 100 if agg[s][2] is not None else 0 for s in species]
    fmean = [agg[s][3] * 100 if agg[s][3] is not None else None for s in species]
    fstd = [agg[s][4] * 100 if agg[s][4] is not None else 0 for s in species]

    fig = go.Figure()
    fig.add_bar(
        name="Pooled (group-weighted)", x=species, y=pooled,
        marker_color="#2c7fb8",
        text=[f"{v:.0f}" if v is not None else "" for v in pooled],
        textposition="outside",
    )
    fig.add_bar(
        name="Seed mean (±std across 20 draws)", x=species, y=smean,
        marker_color="#7fcdbb",
        error_y={"type": "data", "array": sstd, "visible": True},
    )
    fig.add_bar(
        name="Fold-macro (equal weight per location, ±std across folds)",
        x=species, y=fmean, marker_color="#edae49",
        error_y={"type": "data", "array": fstd, "visible": True},
    )
    fig.update_layout(
        title={"text": f"Per-species LOLO accuracy ({prof_label}) — {exp_name}",
               "font": {"size": 20}},
        barmode="group", bargap=0.25, bargroupgap=0.08,
        yaxis={"title": "accuracy (%)", "range": [0, 108], "tickfont": {"size": 14},
               "title_font": {"size": 16}, "gridcolor": "#e6e6e6"},
        xaxis={"title": "species", "tickangle": -30, "tickfont": {"size": 14},
               "title_font": {"size": 16}},
        template="plotly_white",
        font={"size": 14},
        height=720, width=max(1100, 120 * len(species)),
        legend={"orientation": "h", "y": -0.28, "font": {"size": 13},
                "x": 0.5, "xanchor": "center"},
        margin={"t": 70, "b": 120},
    )
    fig.update_traces(textfont_size=12, selector={"type": "bar"})
    return fig


# ----------------------------------------------------------------------------
# FIGURE 2: species x location grid  (heatmaps: accuracy + seed-std)
# ----------------------------------------------------------------------------
def _gallery_hover_str(c: "Cell", is_pb: bool) -> str:
    if c.n_images is None and not c.gallery_info and not c.query_info:
        return ""
    parts = []
    if c.n_images is not None:
        parts.append(f"query: {c.n_images} imgs ({c.n_groups} groups)")
    # Query shot-type (part) mix: counts + percent of the cell's query images.
    qi = c.query_info
    if qi:
        tot = sum(qi.get(k, 0) for k in ("leaf", "internode_cluster", "node", "whole", "unlabelled"))

        def _fpart(key: str) -> str:
            n = qi.get(key, 0)
            return f"{n}({round(100 * n / tot)}%)" if tot else str(n)

        s = (f"query parts: L={_fpart('leaf')} I={_fpart('internode_cluster')} "
             f"N={_fpart('node')} W={_fpart('whole')}")
        if qi.get("unlabelled"):
            s += f" ?={_fpart('unlabelled')}"
        parts.append(s)
    if is_pb:
        gi = c.gallery_info
        if gi:
            leaf = gi.get("leaf", 0)
            ic = gi.get("internode_cluster", 0)
            node = gi.get("node", 0)
            whole = gi.get("whole", 0)
            total = leaf + ic + node + whole
            parts.append(f"gallery: L={leaf:.0f} I={ic:.0f} N={node:.0f} W={whole:.0f} (k={total:.0f})")
    else:
        ng = c.gallery_info.get("n_gallery")
        nl = c.gallery_info.get("n_gallery_locs")
        if ng is not None:
            parts.append(f"gallery: {ng} imgs, {nl} locs")
    return "<br>".join(parts)


def fig_species_location_grid(cells: List[Cell], seed_order: List[int], exp_name: str,
                              prof_label: str = "clean",
                              species_order: Optional[List[str]] = None,
                              loc_order: Optional[List[str]] = None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sp_agg = _species_aggregates(cells, seed_order)
    loc_pool: Dict[str, float] = {}
    for loc in {c.loc for c in cells}:
        lc = [c for c in cells if c.loc == loc]
        loc_pool[loc] = _pooled(lc) or 0.0

    # Shared axis order (cross-experiment comparison) if given, else worst-first
    # by this run's own pooled accuracy.
    species = _apply_order(
        sorted({c.species for c in cells}), species_order,
        fallback_sort_key=lambda s: (sp_agg[s][0] is None, sp_agg[s][0] or 0),
    )
    locs = _apply_order(
        sorted({c.loc for c in cells}), loc_order,
        fallback_sort_key=lambda l: loc_pool[l],
    )

    sp_idx = {s: i for i, s in enumerate(species)}
    loc_idx = {l: i for i, l in enumerate(locs)}

    acc = np.full((len(species), len(locs)), np.nan)
    std = np.full((len(species), len(locs)), np.nan)
    is_pb = any("leaf" in c.gallery_info for c in cells)
    custom = np.full((len(species), len(locs)), "", dtype=object)
    for c in cells:
        i, j = sp_idx[c.species], loc_idx[c.loc]
        acc[i, j] = float(c.seed_correct.sum() / (c.n_groups * len(c.seeds)))  # pooled = seed mean
        std[i, j] = float(c.seed_acc.std(ddof=1)) if c.seed_acc.size > 1 else 0.0
        custom[i, j] = _gallery_hover_str(c, is_pb)

    acc_text = [[("" if np.isnan(v) else f"{v*100:.0f}") for v in row] for row in acc]
    std_text = [[("" if np.isnan(v) else f"{v*100:.0f}") for v in row] for row in std]

    fig = make_subplots(
        rows=2, cols=1, vertical_spacing=0.13,
        subplot_titles=(
            "<b>(a) Accuracy</b>  (pooled = seed-mean; cell text = accuracy %)",
            "<b>(b) Gallery-draw instability</b>  (std across 20 seeds; cell text = std %)",
        ),
    )
    fig.add_trace(
        go.Heatmap(
            z=acc, x=locs, y=species, text=acc_text, texttemplate="%{text}",
            customdata=custom,
            textfont={"size": 12}, zmin=0, zmax=1, colorscale="RdYlGn",
            xgap=2, ygap=2, colorbar={"title": "acc", "len": 0.42, "y": 0.80,
                                      "tickfont": {"size": 12}},
            hovertemplate="species=%{y}<br>loc=%{x}<br>acc=%{z:.2f}<br>%{customdata}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=std, x=locs, y=species, text=std_text, texttemplate="%{text}",
            customdata=custom,
            textfont={"size": 12}, zmin=0, zmax=0.5, colorscale="Reds",
            xgap=2, ygap=2, colorbar={"title": "seed std", "len": 0.42, "y": 0.20,
                                      "tickfont": {"size": 12}},
            hovertemplate="species=%{y}<br>loc=%{x}<br>seed std=%{z:.2f}<br>%{customdata}<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.update_xaxes(tickangle=-45, tickfont={"size": 13}, row=1, col=1)
    fig.update_xaxes(tickangle=-45, tickfont={"size": 13}, row=2, col=1)
    fig.update_yaxes(tickfont={"size": 14}, row=1, col=1)
    fig.update_yaxes(tickfont={"size": 14}, row=2, col=1)
    fig.update_layout(
        title={"text": f"Species &times; location LOLO grid ({prof_label}) — {exp_name}"
                       f"<br><sup>blank cell = species absent at that location; "
                       f"hover a cell for its query shot-type mix + gallery composition</sup>",
               "font": {"size": 20}},
        template="plotly_white",
        font={"size": 13},
        height=max(1100, 150 * len(species)),
        width=max(1300, 42 * len(locs)),
        margin={"t": 110, "b": 230},
    )
    for ann in fig["layout"]["annotations"]:
        ann["font"] = {"size": 15}
    return fig


# ----------------------------------------------------------------------------
# FIGURE 3: confusion matrix  (row-normalised, true x predicted)
# ----------------------------------------------------------------------------
def fig_confusion_matrix(data: dict, exp_name: str, schema: str, profile: str,
                         prof_label: str = "clean"):
    import plotly.graph_objects as go

    names = _class_names(data)
    summ = _summary(data, schema, profile)
    if "confusion_matrix" not in summ:
        print(f"[figure] no confusion_matrix in summary for '{profile}' — skipping fig 3 "
              f"(rerun the eval to emit it).")
        return None
    cm = np.array(summ["confusion_matrix"], dtype=float)
    # rows = true, cols = predicted. Drop rows that were never queried
    # (single-location species are skipped from scoring) but KEEP all columns —
    # other species are still mispredicted *into* those single-location classes.
    row_sums = cm.sum(axis=1)
    keep = [i for i in range(len(names)) if row_sums[i] > 0]
    true_names = [names[i] for i in keep]

    norm = np.full((len(keep), len(names)), np.nan)
    for r, i in enumerate(keep):
        norm[r] = cm[i] / row_sums[i]
    text = [
        ["" if (np.isnan(norm[r, j]) or norm[r, j] == 0) else f"{norm[r, j] * 100:.0f}"
         for j in range(len(names))]
        for r in range(len(keep))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=norm, x=names, y=true_names, text=text, texttemplate="%{text}",
            textfont={"size": 12}, zmin=0, zmax=1, colorscale="Blues",
            xgap=2, ygap=2, colorbar={"title": "row %", "tickformat": ".0%",
                                      "tickfont": {"size": 12}},
            hovertemplate="true=%{y}<br>pred=%{x}<br>%{z:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="predicted species", tickangle=-45,
                     tickfont={"size": 14}, title_font={"size": 16}, side="bottom")
    fig.update_yaxes(title_text="true species", tickfont={"size": 14},
                     title_font={"size": 16}, autorange="reversed")
    fig.update_layout(
        title={"text": f"Row-normalised confusion matrix ({prof_label}, pooled over folds &amp; seeds) — {exp_name}"
                       f"<br><sup>rows = queried species; columns include single-location species "
                       f"that only ever appear as mispredictions</sup>",
               "font": {"size": 20}},
        template="plotly_white",
        font={"size": 13},
        height=max(620, 78 * len(keep) + 240),
        width=max(950, 70 * len(names)),
        margin={"t": 110, "b": 160, "l": 170},
    )
    return fig


# ----------------------------------------------------------------------------
# Overall (whole-run) evaluation summary  — surfaced into the HTML
# ----------------------------------------------------------------------------
def _overall(cells: List[Cell], seed_order: List[int],
             summary: Optional[dict] = None) -> Optional[dict]:
    """Aggregate every cell into the three headline numbers (pooled / seed / fold).

    Pooled and seed mean/std are computed from the per-seed cell data (they are
    not stored in the eval summary). The fold-macro mean/std are taken DIRECTLY
    from the eval script's own ``summary`` (mean_accuracy / std_accuracy) so the
    HTML headline matches the result JSON exactly — the eval averages each
    location's own n_correct/n_samples with equal weight per fold, which differs
    subtly from re-pooling the cells here.
    """
    if not cells:
        return None
    pooled = _pooled(cells)
    smean, sstd = _seed_mean_std(cells, seed_order)
    by_loc = {c.loc for c in cells}
    if summary and summary.get("mean_accuracy") is not None:
        fmean = summary.get("mean_accuracy")
        fstd = summary.get("std_accuracy", 0.0)
        n_folds = summary.get("n_locations", len(by_loc))
    else:
        # Fallback: re-pool per location from the cells.
        grp: Dict[str, List[Cell]] = {}
        for c in cells:
            grp.setdefault(c.loc, []).append(c)
        loc_acc = [a for a in (_pooled(cs) for cs in grp.values()) if a is not None]
        fa = np.asarray(loc_acc, dtype=float)
        fmean = float(fa.mean()) if fa.size else None
        fstd = float(fa.std(ddof=1)) if fa.size > 1 else 0.0
        n_folds = len(by_loc)
    return {
        "pooled": pooled, "seed_mean": smean, "seed_std": sstd,
        "fold_mean": fmean, "fold_std": fstd,
        "n_folds": n_folds, "n_species": len({c.species for c in cells}),
        "n_cells": len(cells),
    }


def _meta(data: dict, schema: str, profile: str) -> dict:
    """Run metadata, hiding the plain-LOLO vs part-balanced schema difference."""
    cfg = data.get("config", {})

    def g(*keys, default=None):
        for k in keys:
            if k in data:
                return data[k]
            if k in cfg:
                return cfg[k]
        return default

    n_seeds = g("n_gallery_seeds") or len(
        data.get("gallery_seeds", cfg.get("gallery_seeds", [])))
    return {
        "experiment": data.get("experiment_name"),
        "schema": "plain LOLO" if schema == "by_profile" else "part-balanced",
        "backbone": g("backbone"),
        "classifier": g("classifier"),
        "k_shot": g("k_shot", "k_equivalent"),
        "j_per_part": g("j_per_part"),
        "n_query": g("n_query"),
        "n_seeds": n_seeds,
        "n_flagged": g("n_flagged_excluded"),
    }


def _overall_html(ov: Optional[dict], meta: dict, profile: str) -> str:
    if ov is None:
        return ""

    def pct(v):
        return "n/a" if v is None else f"{v * 100:.2f}%"

    def pm(m, s):
        return "n/a" if m is None else f"{m * 100:.2f}% &plusmn; {s * 100:.2f}"

    cards = [
        ("Pooled accuracy", pct(ov["pooled"]),
         "group-weighted over all folds &amp; seeds (single point estimate)"),
        ("Seed mean", pm(ov["seed_mean"], ov["seed_std"]),
         f"mean &plusmn; std across {meta['n_seeds']} gallery draws (support-set stability)"),
        ("Fold-macro mean", pm(ov["fold_mean"], ov["fold_std"]),
         f"equal weight per location, across {ov['n_folds']} folds (cross-site robustness)"),
    ]
    card_html = "".join(
        f"<div class='card'><div class='cardlabel'>{l}</div>"
        f"<div class='cardval'>{v}</div><div class='carddesc'>{d}</div></div>"
        for l, v, d in cards
    )
    j = f" (J={meta['j_per_part']}/part)" if meta.get("j_per_part") else ""
    metarow = (
        f"<b>{meta['schema']}</b> &middot; branch/profile: <b>{profile}</b> &middot; "
        f"backbone: {meta['backbone']} &middot; classifier: {meta['classifier']} &middot; "
        f"k={meta['k_shot']}{j} &middot; n_query={meta['n_query']} &middot; "
        f"{meta['n_seeds']} seeds &middot; {ov['n_species']} species &middot; "
        f"{ov['n_folds']} folds &middot; {meta['n_flagged']} flagged imgs excluded"
    )
    return (
        "<div class='overall'>"
        "<h2 style='border:none;margin-top:0;'>Overall evaluation results</h2>"
        f"<div class='cards'>{card_html}</div>"
        f"<div class='meta'>{metarow}</div>"
        "<div class='note'>Pooled &equiv; SEED mean by construction (query groups fixed "
        "across seeds); the seed &plusmn;std isolates gallery-draw stability. Fold-macro "
        "re-weights every location equally, so it diverges from pooled for "
        "location-imbalanced species.</div>"
        "</div>"
    )


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default=None, help="experiment name under results/")
    ap.add_argument("--results", default=None, help="explicit path to results json")
    ap.add_argument("--mode", default=None,
                    help="profile/branch to plot: clean, low_quality (plain LOLO) "
                         "or part_balanced, random_k (part-balanced). Default: auto.")
    ap.add_argument("--order-ref", dest="order_ref",
                    default="eval_lolo_dinov3_vits_lp_20seed_clean_k20",
                    help="experiment whose species/location accuracy ordering is "
                         "reused for the grid + bar-chart axes, so figures from "
                         "different runs line up cell-for-cell. Default: the canonical "
                         "plain-LOLO clean run. Pass 'self' (or '') to order each "
                         "figure by its own accuracy instead.")
    args = ap.parse_args()

    path = _resolve_results(args.experiment, args.results)
    data = json.load(open(path, encoding="utf-8"))
    exp_name = data.get("experiment_name", path.parent.name)
    n_seeds = data.get("n_gallery_seeds", len(data.get("gallery_seeds", []))) \
        or data.get("config", {}).get("n_gallery_seeds", 0)

    schema, profile, avail = _detect(data, args.mode)
    print(f"Loaded: {path}")
    print(f"Experiment: {exp_name}  |  gallery seeds: {n_seeds}  |  "
          f"schema: {schema}  |  plotting: '{profile}'  (available: {avail})")

    cells = _extract_cells(data, schema, profile)
    seed_order = _seed_order(data, cells)

    report_per_species(cells, seed_order, _class_names(data), profile)
    report_per_fold(cells, seed_order, profile)

    # ── Shared axis ordering ────────────────────────────────────────────────
    # Order the species + location axes by a single reference run so that grids
    # from different experiments (plain LOLO vs part-balanced) are directly
    # comparable. Default reference = the canonical plain-LOLO clean run; pass
    # --order-ref self to fall back to per-figure worst-first ordering.
    species_order = loc_order = None
    ref = (args.order_ref or "").strip()
    if ref and ref.lower() != "self":
        try:
            ref_path = _resolve_results(ref, None)
            if ref_path.resolve() == path.resolve():
                # plotting the reference itself: its self-order IS the shared order
                species_order, loc_order = _order_from_cells(cells, seed_order)
                print(f"Axis order: this run is the reference ({ref}).")
            elif ref_path.exists():
                ref_data = json.load(open(ref_path, encoding="utf-8"))
                rs, rp, _ = _detect(ref_data, None)
                ref_cells = _extract_cells(ref_data, rs, rp)
                species_order, loc_order = _order_from_cells(
                    ref_cells, _seed_order(ref_data, ref_cells))
                print(f"Axis order locked to reference: {ref} ('{rp}').")
            else:
                print(f"[order] reference '{ref}' not found — self-ordering.")
        except (FileNotFoundError, ValueError) as e:
            print(f"[order] could not load reference '{ref}' ({e}) — self-ordering.")
    else:
        print("Axis order: self (per-figure worst-first).")

    fig1 = fig_species_accuracy(cells, seed_order, exp_name, profile,
                                species_order=species_order)
    fig2 = fig_species_location_grid(cells, seed_order, exp_name, profile,
                                     species_order=species_order, loc_order=loc_order)
    fig3 = fig_confusion_matrix(data, exp_name, schema, profile, profile)

    figdir = _project_root() / "results" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    out = figdir / f"lolo_figures_{exp_name}_{profile}.html"
    # plotly.js loaded once (fig1 via CDN), remaining figures as bare divs
    div1 = fig1.to_html(include_plotlyjs="cdn", full_html=False)
    div2 = fig2.to_html(include_plotlyjs=False, full_html=False)
    sections = [
        ("Figure 1. Per-species accuracy (pooled vs seed vs fold-macro)", div1),
        ("Figure 2. Species &times; location grid (accuracy + gallery-draw instability)", div2),
    ]
    if fig3 is not None:
        sections.append(("Figure 3. Confusion matrix (row-normalised)",
                         fig3.to_html(include_plotlyjs=False, full_html=False)))

    # Overall (whole-run) headline numbers, surfaced at the top of the page.
    overall_block = _overall_html(
        _overall(cells, seed_order, _summary(data, schema, profile)),
        _meta(data, schema, profile), profile)

    body = "".join(f"<h2>{title}</h2><div class='fig'>{div}</div>" for title, div in sections)
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>LOLO figures — {exp_name} ({profile})</title>"
        "<style>body{font-family:sans-serif;margin:24px;max-width:1700px;}"
        "h1{font-size:22px;} h2{font-size:17px;margin-top:40px;border-top:1px solid #ccc;"
        "padding-top:18px;} .fig{margin-bottom:8px;overflow-x:auto;}"
        ".overall{margin:18px 0 8px;padding:20px 22px;border:1px solid #cfd8dc;"
        "border-radius:10px;background:#f6f9fb;}"
        ".cards{display:flex;flex-wrap:wrap;gap:16px;margin:6px 0 14px;}"
        ".card{flex:1 1 220px;min-width:220px;padding:14px 16px;background:#fff;"
        "border:1px solid #e0e6ea;border-radius:8px;}"
        ".cardlabel{font-size:13px;color:#607d8b;text-transform:uppercase;"
        "letter-spacing:.04em;}"
        ".cardval{font-size:28px;font-weight:700;color:#1b3a4b;margin:4px 0;}"
        ".carddesc{font-size:12px;color:#78909c;line-height:1.35;}"
        ".overall .meta{font-size:13px;color:#37474f;margin-top:4px;}"
        ".overall .note{font-size:12px;color:#78909c;margin-top:10px;line-height:1.4;}"
        "</style></head><body>"
        f"<h1>LOLO figures — {exp_name} — '{profile}' ({n_seeds} gallery seeds)</h1>"
        f"{overall_block}{body}</body></html>"
    )
    out.write_text(html, encoding="utf-8")
    print(f"[figure] combined ({len(sections)} figures) -> {out}")


if __name__ == "__main__":
    main()
