#!/usr/bin/env python3
"""
seed_db.py — Pre-populate the BamboID SQLite database with all 13 bamboo species.

Reads   : annotated.json (quality-controlled Label Studio export)
          organized/     (raw image tree: organized/{location}/{species}/*.jpg)
Writes  : a ready-to-deploy species.db  (copy to Pi with scp)

Workflow
--------
1. Parse annotated.json; exclude images flagged possibly_wrong / definitely_wrong.
2. Resolve URL references  →  local file paths under --images root.
3. Load DINO ViT-S/16 (frozen backbone, same as the app model).
4. For each species encode ALL clean annotated images  →  (n × 384) matrix.
5. Insert species metadata + prototype matrix into BambooDatabase.

Usage
-----
    # From the project root:
    python hardware/scripts/seed_db.py \\
        --annotated baseline/bamboo-fsl/results/annotated.json \\
        --images    C:/Users/user/Desktop/data/organized \\
        --output    species_seed.db

    # Then copy to the Pi:
    scp species_seed.db rpi@<ip>:~/.local/share/bamboid/species.db

    # Or shorter (uses defaults if run from project root):
    python hardware/scripts/seed_db.py

Notes
-----
- All clean annotated images are used as support (not capped at k=10).
  The LP head in identify() benefits from richer support data.
- Edit SPECIES_META below to correct or extend scientific names / descriptions
  before running — the app displays these fields in the species profile.
- If the output DB already exists it is overwritten; stop the app on the Pi
  first so SQLite isn't locked.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── Resolve project paths ──────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent          # hardware/scripts/
_HW   = _HERE.parent                             # hardware/
_ROOT = _HW.parent                               # project root

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError in PowerShell)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Allow "from bamboo.xxx import ..." when running from any directory
if str(_HW) not in sys.path:
    sys.path.insert(0, str(_HW))

from bamboo.database import BambooDatabase       # noqa: E402
from bamboo.model    import DinoLinearProbeModel  # noqa: E402

# ── Species metadata ───────────────────────────────────────────────────────
# Edit these entries to correct scientific names or add descriptions.
# Keys are the dataset slugs used in annotated.json data.species.
# scientific_name must be unique in the DB (it is the primary display label).

SPECIES_META: dict[str, dict] = {
    "bagacay": {
        "scientific_name": "Schizostachyum lumampao",
        "common_name":     "Bagacay",
        "origin":          "Philippines (Luzon, Visayas)",
        "description":     "A native Philippine bamboo with thin-walled culms. "
                           "Commonly found in lowland forests and grassland margins.",
        "uses":            "Weaving, basketry, furniture, construction scaffolding",
        "propagation":     "Rhizome division, culm cuttings",
    },
    "bangto": {
        "scientific_name": "Bambusa sp. 'Bangto'",
        "common_name":     "Bangto",
        "origin":          "Philippines",
        "description":     "A clumping bamboo locally known as 'bangto'. "
                           "Scientific identification pending confirmation.",
        "uses":            "Construction, fencing",
        "propagation":     "Culm cuttings, rhizome division",
    },
    "bayug": {
        "scientific_name": "Bambusa merrilliana",
        "common_name":     "Bayug",
        "origin":          "Philippines (endemic)",
        "description":     "An endemic Philippine bamboo with stout culms. "
                           "Commonly called 'bayug' in the Visayas region.",
        "uses":            "Heavy construction, flooring, furniture",
        "propagation":     "Culm cuttings, rhizome division",
    },
    "bolo": {
        "scientific_name": "Gigantochloa levis",
        "common_name":     "Bolo (Kawayan Bolo)",
        "origin":          "Philippines, Southeast Asia",
        "description":     "One of the most economically important Philippine bamboos. "
                           "Large, straight culms with thick walls; widely cultivated.",
        "uses":            "Construction, furniture, handicrafts, food (shoots), charcoal",
        "propagation":     "Culm cuttings, rhizome division",
    },
    "botong": {
        "scientific_name": "Bambusa sp. 'Botong'",
        "common_name":     "Botong",
        "origin":          "Philippines",
        "description":     "A clumping bamboo locally known as 'botong'. "
                           "Scientific identification pending confirmation.",
        "uses":            "Construction, fencing, furniture",
        "propagation":     "Culm cuttings, rhizome division",
    },
    "budha": {
        "scientific_name": "Bambusa vulgaris 'Wamin'",
        "common_name":     "Buddha Belly Bamboo (Budha)",
        "origin":          "Southeast Asia (widely cultivated)",
        "description":     "Ornamental bamboo with swollen, bulging internodes "
                           "giving a distinctive 'buddha belly' appearance. "
                           "Commonly planted as a garden accent plant.",
        "uses":            "Ornamental, landscaping, crafts",
        "propagation":     "Culm cuttings, offsets",
    },
    "chinese-bamboo": {
        "scientific_name": "Bambusa glaucescens",
        "common_name":     "Chinese Bamboo (Hedge Bamboo)",
        "origin":          "China, Southeast Asia (widely planted)",
        "description":     "A dense clumping bamboo with slender culms. "
                           "Widely planted as a hedge, windbreak, or ornamental. "
                           "Glaucous culms; tolerates clipping well.",
        "uses":            "Hedging, ornamental, small crafts, erosion control",
        "propagation":     "Culm cuttings, division",
    },
    "golden-bamboo": {
        "scientific_name": "Bambusa vulgaris var. striata",
        "common_name":     "Golden Bamboo (Kawayan Dilaw)",
        "origin":          "Southeast Asia (widely cultivated)",
        "description":     "A striking ornamental bamboo with bright yellow culms "
                           "featuring green stripes. A cultivar of the common bamboo "
                           "(Bambusa vulgaris) selected for its golden coloration.",
        "uses":            "Ornamental, landscaping, light construction",
        "propagation":     "Culm cuttings, offsets",
    },
    "green-tiring": {
        "scientific_name": "Schizostachyum sp. 'Green Tiring'",
        "common_name":     "Green Tiring",
        "origin":          "Philippines",
        "description":     "A Philippine bamboo locally called 'tiring'. "
                           "Slender culms with green coloration. "
                           "Exact species identification pending.",
        "uses":            "Weaving, light construction, crafts",
        "propagation":     "Culm cuttings, rhizome division",
    },
    "tinik": {
        "scientific_name": "Bambusa blumeana",
        "common_name":     "Tinik (Kawayan Tinik / Spiny Bamboo)",
        "origin":          "Philippines, Southeast Asia",
        "description":     "The most common spiny bamboo in the Philippines. "
                           "Dense clumps with thorny branches at the lower nodes; "
                           "used extensively for living fences and hedgerows. "
                           "Culms are strong and durable.",
        "uses":            "Living fences, construction, furniture, food (shoots)",
        "propagation":     "Culm cuttings, rhizome division, offsets",
    },
    "unknown-species-1": {
        "scientific_name": "Unknown Species 1",
        "common_name":     "Unknown Species 1",
        "origin":          "Philippines",
        "description":     "Unidentified bamboo species encountered during fieldwork. "
                           "Awaiting botanical verification.",
        "uses":            "—",
        "propagation":     "—",
    },
    "unknown-species-3": {
        "scientific_name": "Unknown Species 3",
        "common_name":     "Unknown Species 3",
        "origin":          "Philippines",
        "description":     "Unidentified bamboo species encountered during fieldwork. "
                           "Awaiting botanical verification.",
        "uses":            "—",
        "propagation":     "—",
    },
    "yellow-tiring": {
        "scientific_name": "Schizostachyum sp. 'Yellow Tiring'",
        "common_name":     "Yellow Tiring",
        "origin":          "Philippines",
        "description":     "A Philippine bamboo locally called 'tiring'. "
                           "Similar to Green Tiring but with yellowish culm coloration. "
                           "Exact species identification pending.",
        "uses":            "Weaving, light construction, crafts",
        "propagation":     "Culm cuttings, rhizome division",
    },
}

# ── Defaults ───────────────────────────────────────────────────────────────
_DEFAULT_ANNOTATED = _ROOT / "baseline" / "bamboo-fsl" / "results" / "annotated.json"
_DEFAULT_IMAGES    = Path(r"C:/Users/user/Desktop/data/organized")
_DEFAULT_OUTPUT    = Path("species_seed.db")
_URL_SEGMENT       = "/organized/"   # strip everything up to and including this


# ── Helpers ────────────────────────────────────────────────────────────────

def load_clean_images(annotated_path: Path, images_root: Path) -> dict[str, list[Path]]:
    """Parse annotated.json, drop flagged images, return local paths by species."""
    print(f"Loading annotations from {annotated_path} …")
    with open(annotated_path, encoding="utf-8") as f:
        data = json.load(f)

    _EXCLUDE = {"possibly_wrong", "definitely_wrong"}
    by_species: dict[str, list[Path]] = defaultdict(list)
    n_flagged = 0
    n_missing  = 0

    for item in data:
        d   = item.get("data", {})
        sp  = d.get("species", "")
        url = d.get("image",   "")
        if not sp or not url:
            continue

        # Exclude flagged images
        is_flagged = any(
            choice in _EXCLUDE
            for ann in item.get("annotations", [])
            for r   in ann.get("result", [])
            if r.get("from_name") == "species_flag"
            for choice in r.get("value", {}).get("choices", [])
        )
        if is_flagged:
            n_flagged += 1
            continue

        # URL → local path:  strip everything up to /organized/
        if _URL_SEGMENT in url:
            rel = url.split(_URL_SEGMENT, 1)[1]
        else:
            rel = url.lstrip("/")

        local = images_root / rel
        if not local.exists():
            n_missing += 1
            if n_missing <= 5:
                print(f"  [WARN] missing: {local}")
            continue

        by_species[sp].append(local)

    total = sum(len(v) for v in by_species.values())
    print(f"  {total} clean images across {len(by_species)} species "
          f"({n_flagged} flagged excluded, {n_missing} files missing)")
    return dict(by_species)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Seed BamboID DB with DINO prototypes.")
    parser.add_argument("--annotated", type=Path, default=_DEFAULT_ANNOTATED,
                        help="Path to annotated.json")
    parser.add_argument("--images",    type=Path, default=_DEFAULT_IMAGES,
                        help="Root of organized/ image tree")
    parser.add_argument("--output",    type=Path, default=_DEFAULT_OUTPUT,
                        help="Output DB path (will be overwritten if it exists)")
    parser.add_argument("--device",    default="cpu",
                        help="PyTorch device: cpu | cuda | mps  (default: cpu)")
    args = parser.parse_args()

    # ── Validate paths ─────────────────────────────────────────────────────
    if not args.annotated.exists():
        sys.exit(f"ERROR: annotated.json not found: {args.annotated}")
    if not args.images.exists():
        sys.exit(f"ERROR: images root not found: {args.images}")

    # ── Delete existing DB so we start clean ──────────────────────────────
    if args.output.exists():
        print(f"Removing existing DB: {args.output}")
        args.output.unlink()

    # ── Load clean image paths ─────────────────────────────────────────────
    by_species = load_clean_images(args.annotated, args.images)

    # ── Load DINO model ────────────────────────────────────────────────────
    print(f"\nLoading DINO ViT-S/16 (device={args.device}) …")
    model = DinoLinearProbeModel(device=args.device)

    # ── Open (create) output DB ────────────────────────────────────────────
    args.output.parent.mkdir(parents=True, exist_ok=True)
    db = BambooDatabase(args.output)

    # ── Register each species ──────────────────────────────────────────────
    t_total = time.perf_counter()

    for slug in sorted(by_species):
        paths = by_species[slug]
        meta  = SPECIES_META.get(slug, {})

        scientific_name = meta.get("scientific_name", slug)
        common_name     = meta.get("common_name",     slug)
        origin          = meta.get("origin",          "")
        description     = meta.get("description",     "")
        uses            = meta.get("uses",             "")
        propagation     = meta.get("propagation",      "")

        print(f"\n[{slug}]  {scientific_name}  ({len(paths)} images)")

        # Insert species row
        try:
            species_id = db.add_species(
                scientific_name=scientific_name,
                common_name=common_name,
                origin=origin,
                description=description,
                uses=uses,
                propagation=propagation,
            )
        except Exception as exc:
            print(f"  ERROR inserting species: {exc} — skipping")
            continue

        # Record support image paths in DB
        for p in paths:
            db.add_species_image(species_id, str(p), is_support=True)

        # Encode all support images → (n × 384) embedding matrix
        t0 = time.perf_counter()
        embeddings = []
        for i, p in enumerate(paths, 1):
            try:
                emb = model.encode(str(p))
                embeddings.append(emb)
            except Exception as exc:
                print(f"  [WARN] encode failed for {p.name}: {exc}")
            if i % 25 == 0 or i == len(paths):
                elapsed = time.perf_counter() - t0
                print(f"  encoded {i}/{len(paths)}  ({elapsed:.1f}s)", end="\r", flush=True)

        import numpy as np
        if not embeddings:
            print(f"\n  ERROR: no embeddings produced — skipping prototype")
            continue

        prototype = np.stack(embeddings)          # (n_support, 384)
        db.save_prototype(species_id, prototype)

        elapsed = time.perf_counter() - t0
        print(f"  encoded {len(embeddings)}/{len(paths)}  ({elapsed:.1f}s)  "
              f"-> prototype shape {prototype.shape}")

    db.close()

    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'─'*60}")
    print(f"Done in {total_elapsed/60:.1f} min  →  {args.output}")
    print(f"\nCopy to Pi:")
    print(f"  scp {args.output} rpi@<ip>:~/.local/share/bamboid/species.db")



if __name__ == "__main__":
    main()
