"""
compare_c1_c2_lolo.py
=====================

Detailed C1 (plain LOLO, random-k gallery) vs C2 (part-balanced LOLO) comparison
report. Reads ONLY the two self-contained result JSONs (no dataset / annotated.json)
per the visualize-from-results-only rule.

  C1 = plain LOLO            results/eval_lolo_dino_lp_20seed_clean_k20/lolo_results.json
       schema: summaries_by_profile['clean'] ; per_location[loc]['per_profile']['clean']
  C2 = part-balanced LOLO    results/eval_lolo_pb_J5_20seed/lolo_pb_results.json
       schema: summaries['part_balanced']    ; per_location[loc]['part_balanced']

Both share the same grid (k=20 / J=5*4=20 equivalent gallery, n_query=5, 20 seeds,
chinese-bamboo@ua-bamboo-center cell-excluded -> 36 folds).

Emits a markdown report to results/figures/lolo_c1_vs_c2_summary.md and stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

LOW_ACC = 0.70        # flag folds with C1 mean acc below this
HIGH_STD = 0.15       # flag folds with C1 std above this (15 pp)
VERY_LOW = 0.20       # "near-zero / very low" drill-down threshold (C1)

PARTS = ["leaf", "internode_cluster", "node", "whole"]


# ---------------------------------------------------------------------------
def _c1_fold(loc_data: dict) -> Optional[dict]:
    return loc_data.get("per_profile", {}).get("clean")


def _c2_fold(loc_data: dict) -> Optional[dict]:
    return loc_data.get("part_balanced")


def _fmt_pct(v: Optional[float], nd: int = 1) -> str:
    return "  -  " if v is None else f"{v * 100:.{nd}f}"


def _part_str(comp: Dict[str, float]) -> str:
    if not comp:
        return "n/a"
    tot = sum(comp.get(p, 0) for p in PARTS) + comp.get("unlabelled", 0)
    bits = []
    for p, lab in zip(PARTS, ("L", "I", "N", "W")):
        n = comp.get(p, 0)
        bits.append(f"{lab}={n:g}")
    s = " ".join(bits)
    if comp.get("unlabelled"):
        s += f" ?={comp['unlabelled']:g}"
    return f"{s} (k={tot:g})"


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="C1 (plain LOLO) vs C2 (part-balanced) comparison.")
    ap.add_argument("--c1", default="eval_lolo_dino_lp_20seed_clean_k20",
                    help="plain-LOLO experiment dir under results/ (reads lolo_results.json)")
    ap.add_argument("--c2", default="eval_lolo_pb_J5_20seed",
                    help="part-balanced experiment dir under results/ (reads lolo_pb_results.json)")
    ap.add_argument("--out", default=None,
                    help="output markdown path (default: results/figures/lolo_c1_vs_c2_summary"
                         "[_<c1>__<c2>].md)")
    args = ap.parse_args()

    c1_path = ROOT / "results" / args.c1 / "lolo_results.json"
    c2_path = ROOT / "results" / args.c2 / "lolo_pb_results.json"
    c1 = json.load(open(c1_path, encoding="utf-8"))
    c2 = json.load(open(c2_path, encoding="utf-8"))

    single_loc = list(c2["dataset"].get("single_location_species", []))
    part_pool = c2["dataset"].get("per_species_part_pool", {})  # global shot-type pool / species

    # ── Per-fold table over the shared locations ────────────────────────────
    c1_locs = set(c1["per_location"])
    c2_locs = set(c2["per_location"])
    shared = sorted(c1_locs & c2_locs)
    only_c1 = sorted(c1_locs - c2_locs)
    only_c2 = sorted(c2_locs - c1_locs)

    # Exclusion policy (user choice): EXCLUDE THE SPECIES, KEEP THE FOLDS.
    # The four single-location species are auto-skipped everywhere (never have an
    # out-of-location gallery), so they already never appear as a scored query.
    # We therefore keep every fold that still has >=1 scoreable species and drop
    # only folds that become empty once the single-location species are removed
    # (e.g. a site whose ONLY species is single-location). Multi-location species
    # co-located with a single-location one (green-tiring/tinik/yellow-tiring) are
    # fully retained.
    def _n_scored(fold: Optional[dict]) -> int:
        if not fold:
            return 0
        return sum(
            1 for sp, sd in fold.get("per_species", {}).items()
            if isinstance(sd, dict) and not sd.get("skipped")
            and sd.get("accuracy") is not None
        )

    excluded_folds = sorted(
        loc for loc in shared
        if _n_scored(_c1_fold(c1["per_location"][loc])) == 0
    )

    rows: List[Tuple[str, Optional[float], Optional[float], Optional[float], Optional[float]]] = []
    for loc in shared:
        if loc in excluded_folds:
            continue
        f1 = _c1_fold(c1["per_location"][loc])
        f2 = _c2_fold(c2["per_location"][loc])
        rows.append((
            loc,
            f1.get("accuracy") if f1 else None,
            f1.get("accuracy_std") if f1 else None,
            f2.get("accuracy") if f2 else None,
            f2.get("accuracy_std") if f2 else None,
        ))

    # ── Overall aggregates (across included folds; macro = equal weight/fold) ─
    def agg(idx_mean: int, idx_std: int):
        accs = [r[idx_mean] for r in rows if r[idx_mean] is not None]
        a = np.asarray(accs, dtype=float)
        return {
            "mean": float(a.mean()) if a.size else None,
            "macro_std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()) if a.size else None,
            "max": float(a.max()) if a.size else None,
            "n_folds": int(a.size),
        }

    c1_agg = agg(1, 2)
    c2_agg = agg(3, 4)

    # ── Per-species aggregate (across folds where species is in query set) ───
    def per_species(data: dict, fold_getter) -> Dict[str, Tuple[float, float, int]]:
        acc_by_sp: Dict[str, List[float]] = {}
        for loc, ld in data["per_location"].items():
            if loc in excluded_folds:
                continue
            fold = fold_getter(ld)
            if not fold:
                continue
            for sp, sd in fold.get("per_species", {}).items():
                if not isinstance(sd, dict) or sd.get("skipped") or sd.get("accuracy") is None:
                    continue
                acc_by_sp.setdefault(sp, []).append(sd["accuracy"])
        out = {}
        for sp, xs in acc_by_sp.items():
            a = np.asarray(xs, dtype=float)
            out[sp] = (float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0, a.size)
        return out

    c1_sp = per_species(c1, _c1_fold)
    c2_sp = per_species(c2, _c2_fold)
    all_species = sorted(set(c1_sp) | set(c2_sp))

    # ── Flag folds: C1 acc < LOW_ACC or std > HIGH_STD; did C2 recover? ──────
    flagged = []
    for loc, a1, s1, a2, s2 in rows:
        if a1 is None:
            continue
        reasons = []
        if a1 < LOW_ACC:
            reasons.append(f"acc {a1*100:.1f}% < {LOW_ACC*100:.0f}%")
        if s1 is not None and s1 > HIGH_STD:
            reasons.append(f"std {s1*100:.1f}pp > {HIGH_STD*100:.0f}pp")
        if reasons:
            recovered = (a2 is not None and a2 >= LOW_ACC and a2 > a1)
            delta = (a2 - a1) if (a2 is not None) else None
            flagged.append((loc, a1, s1, a2, s2, "; ".join(reasons), recovered, delta))

    # ── Drill-down on very-low C1 folds: query species + gallery shot types ──
    drill = []
    for loc, a1, s1, a2, s2, *_ in flagged:
        if a1 is None or a1 >= VERY_LOW:
            continue
        ld1 = c1["per_location"][loc]
        ld2 = c2["per_location"].get(loc, {})
        f1 = _c1_fold(ld1)
        # query species actually scored in this fold (C1)
        q_species = [sp for sp, sd in f1.get("per_species", {}).items()
                     if isinstance(sd, dict) and not sd.get("skipped") and sd.get("accuracy") is not None]
        c2_gal = ld2.get("gallery_composition", {})
        per_sp_lines = []
        for sp in q_species:
            sd1 = f1["per_species"][sp]
            sd2 = (_c2_fold(ld2) or {}).get("per_species", {}).get(sp, {})
            c1_gal_proxy = part_pool.get(sp, {})       # C1 random-k: not logged -> global pool proxy
            c2_gal_sp = c2_gal.get(sp, {})
            per_sp_lines.append({
                "species": sp,
                "c1_acc": sd1.get("accuracy"),
                "c2_acc": sd2.get("accuracy"),
                "query_parts": ld1.get("query_composition", {}).get(sp, {}),
                "c1_gallery_proxy": c1_gal_proxy,
                "c2_gallery": c2_gal_sp,
            })
        drill.append((loc, a1, a2, per_sp_lines))

    # ── Emit markdown ────────────────────────────────────────────────────────
    out = []
    W = out.append
    W("# LOLO C1 (plain, random-k) vs C2 (part-balanced) — detailed comparison\n")
    W(f"- **C1** = plain LOLO, random-k gallery — `{args.c1}` "
      f"(k={c1.get('k_shot')}, n_query={c1.get('n_query')}, "
      f"{c1.get('n_gallery_seeds')} seeds)")
    W(f"- **C2** = part-balanced LOLO — `{args.c2}` "
      f"(J={c2['config'].get('j_per_part')}/part -> k={c2['config'].get('k_equivalent')}, "
      f"n_query={c2['config'].get('n_query')}, {c2['config'].get('n_gallery_seeds')} seeds, "
      f"branch=part_balanced)")
    W(f"- Shared grid: both cell-exclude chinese-bamboo@ua-bamboo-center.\n")
    W(f"- **Excluded species** (single-location, never scoreable cross-location): "
      f"`{', '.join(single_loc)}`. NOTE: the request listed `unknown-species-1`, "
      f"but that species is multi-location; the data's 4th single-location species "
      f"is `unknown-species-3` — used here.")
    W(f"- **Policy:** exclude the species, KEEP the folds. Multi-location species "
      f"co-located with a single-location one are fully retained.")
    W(f"- **Empty folds dropped** (only a single-location species lived there): "
      f"`{', '.join(excluded_folds) if excluded_folds else 'none'}`.")
    if only_c1 or only_c2:
        W(f"- Folds only in one run (not compared): C1-only `{only_c1}`, C2-only `{only_c2}`.")
    W("")

    # Per-fold table
    W("## 1. Per-fold results (single-location species excluded; folds kept)\n")
    W("| location | c1_mean_acc | c1_std | c2_mean_acc | c2_std | Δ(C2−C1) |")
    W("|---|--:|--:|--:|--:|--:|")
    for loc, a1, s1, a2, s2 in rows:
        d = (a2 - a1) if (a1 is not None and a2 is not None) else None
        W(f"| {loc} | {_fmt_pct(a1)} | {_fmt_pct(s1)} | {_fmt_pct(a2)} | {_fmt_pct(s2)} | "
          f"{('%+.1f' % (d*100)) if d is not None else ' - '} |")
    W("")

    # Overall aggregates
    W("## 2. Overall aggregate metrics (across included folds)\n")
    W("| metric | C1 (plain) | C2 (part-balanced) |")
    W("|---|--:|--:|")
    W(f"| mean fold accuracy | {_fmt_pct(c1_agg['mean'],2)}% | {_fmt_pct(c2_agg['mean'],2)}% |")
    W(f"| macro std (across folds) | {_fmt_pct(c1_agg['macro_std'],2)}pp | {_fmt_pct(c2_agg['macro_std'],2)}pp |")
    W(f"| min fold accuracy | {_fmt_pct(c1_agg['min'],1)}% | {_fmt_pct(c2_agg['min'],1)}% |")
    W(f"| max fold accuracy | {_fmt_pct(c1_agg['max'],1)}% | {_fmt_pct(c2_agg['max'],1)}% |")
    W(f"| n folds | {c1_agg['n_folds']} | {c2_agg['n_folds']} |")
    W("\n*Macro = equal weight per fold (matches the per-fold table above), so it "
      "differs from the group-weighted pooled headline.*\n")

    # Per-species aggregate
    W("## 3. Per-species aggregate (mean across folds where species is queried)\n")
    W("| species | c1_mean | c1_std | c1_nfolds | c2_mean | c2_std | c2_nfolds | Δ(C2−C1) |")
    W("|---|--:|--:|--:|--:|--:|--:|--:|")
    for sp in all_species:
        m1, s1, n1 = c1_sp.get(sp, (None, None, 0))
        m2, s2, n2 = c2_sp.get(sp, (None, None, 0))
        d = (m2 - m1) if (m1 is not None and m2 is not None) else None
        W(f"| {sp} | {_fmt_pct(m1)} | {_fmt_pct(s1)} | {n1} | {_fmt_pct(m2)} | {_fmt_pct(s2)} | {n2} | "
          f"{('%+.1f' % (d*100)) if d is not None else ' - '} |")
    W("")

    # Flagged folds
    W(f"## 4. Flagged folds (C1 acc < {LOW_ACC*100:.0f}% or std > {HIGH_STD*100:.0f}pp) — did C2 recover?\n")
    if not flagged:
        W("_No folds flagged._\n")
    else:
        W("| location | c1_acc | c1_std | c2_acc | c2_std | reason | C2 recovered? | Δ |")
        W("|---|--:|--:|--:|--:|---|:--:|--:|")
        for loc, a1, s1, a2, s2, reason, rec, d in flagged:
            W(f"| {loc} | {_fmt_pct(a1)} | {_fmt_pct(s1)} | {_fmt_pct(a2)} | {_fmt_pct(s2)} | "
              f"{reason} | {'yes' if rec else 'no'} | "
              f"{('%+.1f' % (d*100)) if d is not None else ' - '} |")
        W("\n*\"Recovered\" = C2 fold accuracy >= "
          f"{LOW_ACC*100:.0f}% AND higher than C1.*\n")

    # Drill-down
    W(f"## 5. Drill-down on very-low C1 folds (C1 acc < {VERY_LOW*100:.0f}%)\n")
    W("For C2 the gallery shot-type mix is recorded directly (`gallery_composition`). "
      "C1's random-k gallery is sampled per-seed and **not logged**, so its column "
      "shows the species' **global part pool** (the distribution the random draw is "
      "sampled from) as the best available proxy. Query parts are the held-out "
      "location's actual query shot mix.\n")
    if not drill:
        W("_No folds below the very-low threshold._\n")
    for loc, a1, a2, lines in drill:
        W(f"### {loc} — C1 {a1*100:.1f}% / C2 {(a2*100 if a2 is not None else float('nan')):.1f}%")
        W(f"Query species in fold: `{', '.join(l['species'] for l in lines)}`\n")
        W("| species | c1_acc | c2_acc | query parts (held-out) | C1 gallery (global-pool proxy) | C2 gallery (part-balanced) |")
        W("|---|--:|--:|---|---|---|")
        for l in lines:
            W(f"| {l['species']} | {_fmt_pct(l['c1_acc'])} | {_fmt_pct(l['c2_acc'])} | "
              f"{_part_str(l['query_parts'])} | {_part_str(l['c1_gallery_proxy'])} | "
              f"{_part_str(l['c2_gallery'])} |")
        W("")

    report = "\n".join(out)
    if args.out:
        out_path = Path(args.out)
    elif args.c1 == "eval_lolo_dino_lp_20seed_clean_k20" and args.c2 == "eval_lolo_pb_J5_20seed":
        out_path = ROOT / "results/figures/lolo_c1_vs_c2_summary.md"
    else:
        out_path = ROOT / f"results/figures/lolo_c1_vs_c2_summary_{args.c1}__{args.c2}.md"
    out_path.write_text(report, encoding="utf-8")
    try:
        print(report)
    except UnicodeEncodeError:
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(report)
    print(f"\n[report] written -> {out_path}")


if __name__ == "__main__":
    main()
