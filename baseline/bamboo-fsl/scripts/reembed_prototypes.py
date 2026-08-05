"""
Re-encode all support images in species.db using the current DINOv3 ViT-S+/16
backbone and write fresh (n_support × 384) prototype blobs back to the DB.

This is needed when the DB was populated by a different backbone (e.g. old DINO
ViT-S/16) — the embedding space changes, so the LP and MSP threshold must be
rebuilt from DINOv3 features.  tau (MSP threshold) is recomputed automatically
on the next identify() call once the prototypes are updated.

Usage:
    python scripts/reembed_prototypes.py
    python scripts/reembed_prototypes.py --db results/species.db
    python scripts/reembed_prototypes.py --db results/species.db --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_HW   = _ROOT / "hardware"
if str(_HW) not in sys.path:
    sys.path.insert(0, str(_HW))

from bamboo.model    import DinoLinearProbeModel  # noqa: E402
from bamboo.database import BambooDatabase        # noqa: E402

import numpy as np


def _load_flagged_paths(project_root: Path) -> set[tuple[str, str, str]]:
    """Load flagged images from dataset_manifest.json.

    Returns a set of (location, species, filename) triples so matching works
    regardless of whether DB paths are absolute or relative.
    """
    manifest_path = project_root / "results" / "dataset_manifest.json"
    if not manifest_path.exists():
        print("  WARN manifest not found — skipping flagged-image filter")
        return set()
    try:
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        flagged = set()
        for rec in manifest.get("images", []):
            if rec.get("flagged"):
                p = Path(rec["path"])
                # path structure: .../location/species/filename
                flagged.add((p.parent.parent.name, p.parent.name, p.name))
        if flagged:
            print(f"  Manifest flagged images: {len(flagged)}")
            for loc, sp, fn in sorted(flagged):
                print(f"    {loc}/{sp}/{fn}")
        return flagged
    except Exception as exc:
        print(f"  WARN could not load manifest: {exc}")
        return set()


def _is_flagged(image_path: str, flagged: set) -> bool:
    if not flagged:
        return False
    p = Path(image_path)
    return (p.parent.parent.name, p.parent.name, p.name) in flagged


def _load_species_flagged(project_root: Path) -> set[tuple[str, str, str]]:
    """Load species_flag=possibly_wrong|definitely_wrong from annotated.json.

    Returns set of (location, species, filename) triples.
    Both flag levels are excluded — a mislabelled support image corrupts the LP
    regardless of how confident the annotator was.
    """
    annotated_path = project_root / "results" / "annotated.json"
    if not annotated_path.exists():
        return set()
    try:
        import json
        entries = json.loads(annotated_path.read_text(encoding="utf-8"))
        flagged: set[tuple[str, str, str]] = set()
        for entry in entries:
            for ann in entry.get("annotations", []):
                for r in ann.get("result", []):
                    if r.get("from_name") == "species_flag":
                        d = entry.get("data", {})
                        loc  = d.get("location", "")
                        sp   = d.get("species", "")
                        fn   = d.get("filename", "")
                        if loc and sp and fn:
                            flagged.add((loc, sp, fn))
        if flagged:
            print(f"  annotated.json species_flag images: {len(flagged)}")
        return flagged
    except Exception as exc:
        print(f"  WARN could not load annotated.json: {exc}")
        return set()


def _load_exclude_cells(config_dir: Path) -> set[tuple[str, str]]:
    """Load exclude_cells from configs/dataset/bamboo.yaml → set of (species, location)."""
    yaml_path = config_dir / "configs" / "dataset" / "bamboo.yaml"
    if not yaml_path.exists():
        return set()
    try:
        import yaml
        with yaml_path.open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cells = cfg.get("exclude_cells") or []
        result = {(c["species"], c["location"]) for c in cells if "species" in c and "location" in c}
        if result:
            print(f"  exclude_cells loaded ({len(result)} rule(s)): {result}")
        return result
    except Exception as exc:
        print(f"  WARN could not load bamboo.yaml: {exc}")
        return set()


def _is_excluded(image_path: str, exclude_cells: set) -> bool:
    """Check if path matches an excluded (species, location) cell.

    Path structure: ...organized/{location}/{species}/image.jpg
    """
    if not exclude_cells:
        return False
    p        = Path(image_path)
    species  = p.parent.name        # e.g. chinese-bamboo
    location = p.parent.parent.name # e.g. ua-bamboo-center
    return (species, location) in exclude_cells


def reembed(db_path: Path, dry_run: bool = False) -> None:
    project_root     = Path(__file__).resolve().parent.parent
    exclude_cells    = _load_exclude_cells(project_root)
    flagged_paths    = _load_flagged_paths(project_root)
    species_flagged  = _load_species_flagged(project_root)

    print("Loading DINOv3 ViT-S+/16 ...")
    model = DinoLinearProbeModel(device="cpu", ood_gate=False)

    print(f"Opening DB: {db_path}")
    db = BambooDatabase(db_path=db_path)

    species_list = db.get_all_species()
    print(f"  {len(species_list)} species registered\n")

    total_ok = total_missing = total_err = total_excluded = total_flagged = total_species_flagged = 0

    for sp in species_list:
        sid  = sp["id"]
        name = sp["scientific_name"]
        imgs = db.get_species_images(sid)

        if not imgs:
            print(f"  [{sid:>2}] {name}  — no images, skipping")
            continue

        paths   = [r["image_path"] for r in imgs]
        embs    = []
        missing = []

        for p in paths:
            if _is_excluded(p, exclude_cells):
                total_excluded += 1
                continue
            if _is_flagged(p, flagged_paths):
                total_flagged += 1
                continue
            if _is_flagged(p, species_flagged):
                total_species_flagged += 1
                continue
            if not Path(p).exists():
                missing.append(p)
                continue
            try:
                embs.append(model.encode(p))
            except Exception as exc:
                print(f"       WARN encode failed: {p} — {exc}")
                total_err += 1

        n_ok      = len(embs)
        n_missing = len(missing)
        total_ok      += n_ok
        total_missing += n_missing

        status = f"{n_ok}/{len(paths)} encoded"
        if n_missing:
            status += f"  ({n_missing} missing)"

        if not embs:
            print(f"  [{sid:>2}] {name}  — {status}  SKIP (no embeddings)")
            continue

        emb_matrix = np.stack(embs)   # (n_ok, 384)
        print(f"  [{sid:>2}] {name}  — {status}  shape={emb_matrix.shape}")

        if not dry_run:
            db.save_prototype(sid, emb_matrix)

    db.close()

    print(f"\n{'DRY RUN — ' if dry_run else ''}Done.")
    print(f"  Encoded:          {total_ok}")
    print(f"  Excluded (cell):  {total_excluded}")
    print(f"  Flagged (manifest): {total_flagged}")
    print(f"  Flagged (species):  {total_species_flagged}")
    print(f"  Missing:          {total_missing}")
    print(f"  Errors:           {total_err}")
    if dry_run:
        print("  (no changes written — re-run without --dry-run to apply)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",      default="results/species.db")
    ap.add_argument("--dry-run", action="store_true",
                    help="Encode but do not write back to DB")
    args = ap.parse_args()

    root    = Path(__file__).resolve().parent.parent
    db_path = (root / args.db).resolve()

    if not db_path.exists():
        print(f"DB not found: {db_path}")
        sys.exit(1)

    reembed(db_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
