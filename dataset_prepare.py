"""
dataset_prepare.py
------------------
Phase 1 utility — scans your dataset folder structure and pre-populates
metadata.csv with all fields it can infer automatically (file_path, species,
location, width, height, file_size_kb).

The only column left blank is `shot_type`, which you fill in manually using
Label Studio. After annotation, run this script again with --merge to fold
the Label Studio export back into the final metadata.csv.

BEFORE RUNNING LABEL STUDIO
----------------------------
Start a simple image server in a separate PowerShell window:

    python -m http.server 8082 --directory "C:\\Users\\user\\Desktop\\data\\organized"

Leave that window running while you annotate.

Usage
-----
Step 1 — scan and generate CSV + Label Studio task file:

    python dataset_prepare.py \
        --data_dir C:/Users/user/Desktop/data/organized \
        --output_dir data

Step 2 — after annotating in Label Studio, merge the export:

    python dataset_prepare.py --merge \
        --metadata data/metadata_prepopulated.csv \
        --ls_export data/label_studio_export.json \
        --output data/metadata.csv

Expected folder structure
-------------------------
organized/
    {location}/
        {species}/
            image1.jpg
            image2.jpg
            ...

Supported image extensions: .jpg .jpeg .png .bmp .tiff .tif .webp
"""

import json
import csv
import argparse
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# ── constants ──────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# Flag images above this pixel count (decompression bomb risk)
PIL_PIXEL_LIMIT = 89_478_485  # ~89 megapixels
Image.MAX_IMAGE_PIXELS = PIL_PIXEL_LIMIT

# Simple HTTP server base URL — run:
#   python -m http.server 8082 --directory <your data_dir>
IMAGE_SERVER_URL = "http://localhost:8082"


# ── scan ───────────────────────────────────────────────────────────────────────

def scan_images(data_dir: Path):
    """
    Walk data_dir expecting {location}/{species}/*.ext
    Returns (records, flagged) where records is a list of dicts.
    """
    records = []
    flagged = []

    location_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    if not location_dirs:
        raise ValueError(f"No subdirectories found in {data_dir}")

    print(f"\n{'='*60}")
    print(f"  Scanning : {data_dir.resolve()}")
    print(f"  Structure: {{location}}/{{species}}/images")
    print(f"{'='*60}\n")

    for loc_dir in location_dirs:
        location = loc_dir.name
        species_dirs = sorted([d for d in loc_dir.iterdir() if d.is_dir()])

        loose_images = [
            f for f in loc_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if loose_images:
            print(f"  ⚠️  {len(loose_images)} image(s) directly under '{location}/' "
                  f"with no species folder — assigning species='unknown'")

        all_groups = []
        if loose_images:
            all_groups.append(("unknown", loose_images))
        for species_dir in species_dirs:
            sp_images = sorted([
                f for f in species_dir.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            ])
            all_groups.append((species_dir.name, sp_images))

        for species, image_files in all_groups:
            for img_path in image_files:
                rel_path = img_path.relative_to(data_dir)
                rel_posix = str(rel_path).replace("\\", "/")

                file_size_kb = round(img_path.stat().st_size / 1024, 1)
                width, height = None, None
                flag_reason = None

                try:
                    with Image.open(img_path) as im:
                        width, height = im.size
                        if width * height > PIL_PIXEL_LIMIT:
                            flag_reason = f"DecompressionBomb risk: {width*height:,} px"
                except UnidentifiedImageError:
                    flag_reason = "UnidentifiedImageError (corrupt or unsupported format)"
                except Exception as e:
                    flag_reason = f"Error opening image: {e}"

                record = {
                    "file_path": rel_posix,
                    "species": species,
                    "location": location,
                    "shot_type": "",
                    "width": width or "",
                    "height": height or "",
                    "file_size_kb": file_size_kb,
                    "flagged": "YES" if flag_reason else "NO",
                    "flag_reason": flag_reason or "",
                }
                records.append(record)

                if flag_reason:
                    flagged.append((rel_posix, flag_reason))

    return records, flagged


# ── writers ────────────────────────────────────────────────────────────────────

def write_metadata_csv(records, output_path: Path):
    fieldnames = [
        "file_path", "species", "location", "shot_type",
        "width", "height", "file_size_kb", "flagged", "flag_reason"
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"  ✅ Wrote {len(records)} rows → {output_path}")


def write_flagged_log(flagged, output_path: Path):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Flagged images ({len(flagged)} total)\n")
        f.write("=" * 60 + "\n\n")
        for path, reason in flagged:
            f.write(f"{path}\n  Reason: {reason}\n\n")
    print(f"  ⚠️  Flagged {len(flagged)} image(s) → {output_path}")


def write_label_studio_tasks(records, output_path: Path):
    """
    Generates a Label Studio JSON import file.
    Images are served via a local Python HTTP server at IMAGE_SERVER_URL.

    Start the server before opening Label Studio:
        python -m http.server 8082 --directory <your data_dir>
    """
    tasks = []
    for i, rec in enumerate(records):
        if rec["flagged"] == "YES":
            continue

        # Full http:// URL — no CORS issues, no env var config needed
        image_url = f"{IMAGE_SERVER_URL}/{rec['file_path']}"

        tasks.append({
            "id": i,
            "data": {
                "image": image_url,
                "species": rec["species"],
                "location": rec["location"],
                "file_path": rec["file_path"],
            }
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    print(f"  ✅ Wrote {len(tasks)} Label Studio tasks → {output_path}")
    if tasks:
        print(f"  Sample URL: {tasks[0]['data']['image']}")


def write_launcher_bat(data_dir: Path, output_path: Path):
    """Writes a .bat that starts the image server + Label Studio together."""
    content = f"""@echo off
echo Starting image server on http://localhost:8082 ...
start "Image Server" python -m http.server 8082 --directory "{data_dir}"
timeout /t 2 >nul
echo Starting Label Studio ...
label-studio start
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  ✅ Wrote launcher → {output_path}")


# ── stats ──────────────────────────────────────────────────────────────────────

def print_dataset_stats(records):
    from collections import Counter

    total = len(records)
    n_flagged = sum(1 for r in records if r["flagged"] == "YES")
    species_counts = Counter(r["species"] for r in records)
    location_counts = Counter(r["location"] for r in records)

    print(f"\n{'='*60}")
    print(f"  Dataset summary")
    print(f"{'='*60}")
    print(f"  Total images   : {total}")
    print(f"  Flagged        : {n_flagged}")
    print(f"  Clean images   : {total - n_flagged}")
    print(f"  Species        : {len(species_counts)}")
    print(f"  Locations      : {len(location_counts)}")

    print(f"\n  Per-species counts:")
    for species, count in sorted(species_counts.items(), key=lambda x: -x[1]):
        bar = "█" * (count // 5)
        print(f"    {species:<30} {count:>4}  {bar}")

    print(f"\n  Per-location counts (top 10):")
    for loc, count in sorted(location_counts.items(), key=lambda x: -x[1])[:10]:
        bar = "█" * (count // 5)
        print(f"    {loc:<30} {count:>4}  {bar}")

    counts = list(species_counts.values())
    ratio = max(counts) / min(counts)
    print(f"\n  Imbalance ratio (max/min species): {ratio:.1f}x")
    print(f"  Most images : {max(species_counts, key=species_counts.get)} ({max(counts)})")
    print(f"  Least images: {min(species_counts, key=species_counts.get)} ({min(counts)})")
    print(f"\n{'='*60}\n")


# ── merge ──────────────────────────────────────────────────────────────────────

def merge_label_studio_export(metadata_path: Path, ls_export_path: Path, output_path: Path):
    """
    Reads a Label Studio JSON export and folds shot_type annotations
    back into the pre-populated metadata CSV.
    """
    with open(ls_export_path, "r", encoding="utf-8") as f:
        ls_data = json.load(f)

    shot_type_map = {}
    for task in ls_data:
        file_path = task.get("data", {}).get("file_path", "")
        annotations = task.get("annotations", [])
        if not annotations:
            continue
        results = annotations[0].get("result", [])
        for result in results:
            if result.get("type") == "choices":
                choices = result.get("value", {}).get("choices", [])
                if choices:
                    shot_type_map[file_path] = choices[0]
                    break

    with open(metadata_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    matched = 0
    unmatched = 0
    for row in rows:
        fp = row["file_path"]
        if fp in shot_type_map:
            row["shot_type"] = shot_type_map[fp]
            matched += 1
        else:
            unmatched += 1

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'='*60}")
    print(f"  Merge complete")
    print(f"{'='*60}")
    print(f"  Matched (shot_type filled) : {matched}")
    print(f"  Unmatched (still blank)    : {unmatched}")
    print(f"  Output → {output_path}")

    if unmatched > 0:
        print(f"\n  ⚠️  {unmatched} rows have no shot_type.")
        print(f"     These are flagged images or unannotated tasks.\n")


# ── entry point ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Bamboo dataset metadata preparation")
    parser.add_argument("--merge", action="store_true",
                        help="Merge mode: fold Label Studio export into metadata CSV")
    parser.add_argument("--data_dir", type=str, default="data/raw",
                        help="Dataset root: {location}/{species}/images")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Where to write outputs")
    parser.add_argument("--metadata", type=str, default="data/metadata_prepopulated.csv")
    parser.add_argument("--ls_export", type=str, default="data/label_studio_export.json")
    parser.add_argument("--output", type=str, default="data/metadata.csv")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.merge:
        print("\nRunning in MERGE mode...")
        merge_label_studio_export(
            metadata_path=Path(args.metadata),
            ls_export_path=Path(args.ls_export),
            output_path=Path(args.output),
        )
        return

    # ── scan mode ──────────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    print("\nRunning in SCAN mode...")
    records, flagged = scan_images(data_dir)
    print_dataset_stats(records)

    csv_path = output_dir / "metadata_prepopulated.csv"
    write_metadata_csv(records, csv_path)

    if flagged:
        write_flagged_log(flagged, output_dir / "flagged_images.txt")
    else:
        print("  ✅ No flagged images.")

    ls_path = output_dir / "label_studio_tasks.json"
    write_label_studio_tasks(records, ls_path)

    bat_path = output_dir / "start_labelstudio.bat"
    write_launcher_bat(data_dir, bat_path)

    print(f"""
{'='*60}
  Next steps
{'='*60}
  1. Double-click to start everything:
       {bat_path}

     This opens two windows:
       - Image server on http://localhost:8082
       - Label Studio on http://localhost:8080

  2. Verify images are accessible — open this in your browser:
       {IMAGE_SERVER_URL}/{records[0]['file_path'] if records else 'test.jpg'}
     You should see the image directly.

  3. In Label Studio, create a new project.

  4. Settings → Labeling Interface → Code, paste this XML:

       <View>
         <Image name="image" value="$image"/>
         <Choices name="shot_type" toName="image" choice="single">
           <Choice value="culm-closeup"/>
           <Choice value="leaf-closeup"/>
           <Choice value="sheath-closeup"/>
           <Choice value="medium"/>
           <Choice value="wide"/>
         </Choices>
       </View>

  5. Import: {ls_path}

  6. Annotate all images, export as JSON, then run:

       python dataset_prepare.py --merge \\
         --metadata {csv_path} \\
         --ls_export data/label_studio_export.json \\
         --output data/metadata.csv
{'='*60}
""")


if __name__ == "__main__":
    main()