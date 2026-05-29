#!/usr/bin/env python3
"""
patch_ls_export_urls.py

Fixes image URLs in a Label Studio export + produces a filtered tasks file
for unannotated images — so you can re-import everything without duplicates.

Usage:
    python scripts/patch_ls_export_urls.py <export.json> <old_url> <new_url>

Example:
    python scripts/patch_ls_export_urls.py label_studio/export.json \\
        http://localhost:8010 \\
        http://laptop-b0oem81l:8010

Outputs (in same folder as export.json):
    export_patched.json     -- annotated tasks with fixed URLs, no predictions
    tasks_remaining.json    -- unannotated tasks from fresh tasks_*.json,
                               filtered to exclude already-annotated filenames

Re-import steps (after running this script):
    1. Delete the old project in Label Studio
    2. Create new project → paste config.xml
    3. Import export_patched.json    (restores your annotations, fixed URLs)
    4. Import tasks_remaining.json   (loads the unlabeled tasks, fixed URLs)
    No duplicates — each image appears exactly once.
"""

import json
import sys
import os
import glob


def find_fresh_tasks_file(script_dir: str) -> str | None:
    """Find the latest tasks_*.json in label_studio/."""
    ls_dir = os.path.join(os.path.dirname(script_dir), "label_studio")
    matches = sorted(glob.glob(os.path.join(ls_dir, "tasks_*.json")))
    return matches[-1] if matches else None


def patch(input_file: str, old_url: str, new_url: str):
    out_dir = os.path.dirname(os.path.abspath(input_file))

    # ── load export ──────────────────────────────────────────
    with open(input_file, encoding="utf-8") as f:
        exported = json.load(f)

    # ── patch URLs + strip predictions ───────────────────────
    patched_count = 0
    annotated_filenames = set()

    for task in exported:
        data = task.get("data", {})
        img = data.get("image", "")
        if old_url in img:
            data["image"] = img.replace(old_url, new_url)
            patched_count += 1
        # track filenames that are already annotated
        if data.get("filename"):
            annotated_filenames.add(data["filename"])
        # strip predictions — causes 'db_predictions' error on bulk import
        task.pop("predictions", None)

    # ── write patched export ──────────────────────────────────
    base, ext = os.path.splitext(input_file)
    patched_file = f"{base}_patched{ext}"
    with open(patched_file, "w", encoding="utf-8") as f:
        json.dump(exported, f, indent=2, ensure_ascii=False)

    print(f"[1/2] Patched export")
    print(f"      URL replacements : {patched_count}/{len(exported)}")
    print(f"      Annotated tasks  : {len(exported)}")
    print(f"      Output           : {patched_file}")

    # ── filter fresh tasks to unannotated only ────────────────
    fresh_file = find_fresh_tasks_file(os.path.dirname(os.path.abspath(__file__)))
    if not fresh_file:
        print("\n[2/2] Skipped — no tasks_*.json found in label_studio/")
        print("      Re-run generate_labelstudio_tasks.py first.")
        return

    with open(fresh_file, encoding="utf-8") as f:
        all_tasks = json.load(f)

    remaining = []
    for t in all_tasks:
        if t.get("data", {}).get("filename") in annotated_filenames:
            continue
        # patch URL in remaining tasks too
        img = t.get("data", {}).get("image", "")
        if old_url in img:
            t["data"]["image"] = img.replace(old_url, new_url)
        remaining.append(t)

    # ── merge annotated + remaining into one import file ─────
    merged = exported + remaining
    merged_file = os.path.join(out_dir, "tasks_merged.json")
    with open(merged_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"\n[2/2] Merged for single import")
    print(f"      Total tasks      : {len(all_tasks)}")
    print(f"      Already annotated: {len(exported)}")
    print(f"      Remaining        : {len(remaining)}")
    print(f"      Merged total     : {len(merged)}")
    print(f"      Output           : {merged_file}")
    print(f"\nImport this one file:")
    print(f"  {merged_file}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python scripts/patch_ls_export_urls.py <export.json> <old_url> <new_url>")
        sys.exit(1)
    patch(sys.argv[1], sys.argv[2], sys.argv[3])
