"""
Correct mislabeled camera_prefill / is_rpi fields in annotated.json.

Patches both task data and annotation results in-place. No Label Studio API.
Save is atomic (write to .tmp then os.replace).

Usage (from project root):
    python baseline/bamboo-fsl/scripts/fix_camera_labels.py \
        --locations nagdayao-road-side nagdayao-road-side-sapa millamena calog-road-side \
        --correct-camera redminote_12 \
        [--annotated-json results/annotated.json] \
        [--dry-run]

    Add esperanza-1 to --locations if that site is also confirmed as Redmi Note 12.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

SCRIPT_DIR  = Path(__file__).resolve().parent
FSL_DIR     = SCRIPT_DIR.parent
DEFAULT_JSON = FSL_DIR / "results" / "annotated.json"


def main():
    parser = argparse.ArgumentParser(description="Fix mislabeled camera fields in annotated.json")
    parser.add_argument(
        "--locations", nargs="+", required=True,
        help="Location names whose camera label should be corrected (space-separated)",
    )
    parser.add_argument(
        "--correct-camera", required=True,
        help="The correct camera model string to set (e.g. redminote_12)",
    )
    parser.add_argument(
        "--annotated-json", type=Path, default=DEFAULT_JSON,
        help=f"Path to annotated.json (default: {DEFAULT_JSON})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would change without writing anything",
    )
    args = parser.parse_args()

    affected_set    = set(args.locations)
    correct_camera  = args.correct_camera
    json_path       = args.annotated_json.resolve()

    print(f"Loading {json_path} ...")
    with open(json_path, encoding="utf-8") as f:
        tasks = json.load(f)
    print(f"  {len(tasks):,} tasks total")
    print(f"  Affected locations: {sorted(affected_set)}")
    print(f"  Correcting to: {correct_camera!r}")
    if args.dry_run:
        print("  DRY RUN — no changes will be written\n")

    fixed_count   = 0
    per_location  = Counter()
    ann_result_fixed = 0

    for task in tasks:
        data = task.get("data", {})
        loc  = data.get("location", "")

        if loc not in affected_set:
            continue
        if not data.get("is_rpi"):
            continue

        if not args.dry_run:
            data["camera_prefill"] = correct_camera
            data["is_rpi"]         = False

        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            for r in ann.get("result", []):
                if r.get("from_name") == "camera":
                    if not args.dry_run:
                        r["value"]["choices"] = [correct_camera]
                    ann_result_fixed += 1

        fixed_count      += 1
        per_location[loc] += 1

    print(f"\nTasks to fix: {fixed_count}")
    print(f"Annotation result entries to fix: {ann_result_fixed}")
    print("\nBreakdown by location:")
    for loc, n in sorted(per_location.items()):
        print(f"  {loc}: {n}")

    if args.dry_run:
        print("\nDry run complete. Re-run without --dry-run to apply.")
        return

    if fixed_count == 0:
        print("\nNothing to fix — annotated.json unchanged.")
        return

    tmp_path = json_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, json_path)

    print(f"\nSaved → {json_path}")
    print("Verify: python -c \"import json; d=json.load(open('results/annotated.json')); "
          "print(sum(1 for t in d if t['data'].get('is_rpi')), 'RPi images remaining')\"")


if __name__ == "__main__":
    main()
