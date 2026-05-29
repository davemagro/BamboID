#!/usr/bin/env python3
"""
generate_labelstudio_tasks.py

Generates Label Studio import tasks (JSON) and labeling interface config (XML)
for the bamboo species dataset.

Dataset this script was written for:
  Path      : C:/Users/user/Desktop/data/organized
  Images    : 2112 images, 37 locations, 13 species
  Version   : organized_2112img_37loc_13species

Tags produced per image:
  camera        -- auto from EXIF / no-EXIF → rpicam_3
  primary_part  -- manual (leaf / node / internode_cluster / whole)
  weather       -- auto for rain folders, manual for rest
  environment   -- manual (shaded / partial / open / unclear)
  time_of_day   -- auto from filename timestamp / EXIF (RPi shows warning)

Usage:
    python scripts/generate_labelstudio_tasks.py

Output (in label_studio/):
    tasks_<YYYYMMDD_HHMMSS>.json    -- import this into Label Studio
    config.xml                       -- paste as labeling interface in LS project settings
    manifest_<YYYYMMDD_HHMMSS>.txt  -- dataset fingerprint + generation record

    Only the latest tasks + manifest are kept — previous ones are deleted on each run.

Image serving (run this before opening Label Studio):
    cd C:\\Users\\user\\Desktop\\data
    python -m http.server 8080

    Images are then served at:
      http://localhost:8080/organized/<location>/<species>/<filename>

    Change IMAGE_SERVER_URL below if you use a different port.
"""

import os
import re
import json
import hashlib
import datetime
import warnings
from PIL import Image
from PIL.ExifTags import TAGS

# ── CONFIGURATION ──────────────────────────────────────────────────────────────

DATASET_ROOT      = r"C:\Users\user\Desktop\data\organized"
OUTPUT_DIR        = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "label_studio"
)

# Base URL where images are served.
# Start the server with: cd C:\Users\user\Desktop\data && python -m http.server 8080
IMAGE_SERVER_URL  = "http://laptop-b0oem81l:8010"

# What this script was written for — bump if dataset changes
DATASET_VERSION   = "organized_2112img_37loc_13species"
EXPECTED_IMAGES   = 2112
EXPECTED_LOCATIONS = 37

# ── CAMERA MAPPING ─────────────────────────────────────────────────────────────
# Maps EXIF "Model" field → camera tag value.
# Images with no EXIF are assumed to be Raspberry Pi Camera (no RTC, no EXIF).

EXIF_MODEL_TO_CAMERA = {
    "iPhone 12":    "iphone_12",
    "23129RAA4G":   "redminote_13",   # Xiaomi Redmi Note 13 (Kent / Lovely / Frelyn)
    "Galaxy A05s":  "galaxy_a05s",
}
NO_EXIF_CAMERA = "rpicam_3"

# ── RAIN LOCATIONS ─────────────────────────────────────────────────────────────
# These folder names encode weather=rainy — no manual labeling needed.

RAIN_LOCATIONS = {
    "ua-arc-rain",
    "ua-canteen-rain",
    "ua-canteen-rain-later",
    "ua-center-gate-rain",
}

# ── TIME-OF-DAY BINS ───────────────────────────────────────────────────────────

def hour_to_time_of_day(hour: int) -> str:
    if 5  <= hour < 10: return "morning"
    if 10 <= hour < 14: return "midday"
    if 14 <= hour < 18: return "afternoon"
    return "evening"

def extract_datetime_from_filename(fname: str):
    """Parse datetime from IMG_YYYYMMDD_HHMMSS or img_YYYYMMDD_HHMMSS_NNN patterns.
    Returns (hour: int, datetime_str: str) or (None, None) if no match."""
    m = re.search(r"[_](\d{4})(\d{2})(\d{2})[_](\d{2})(\d{2})(\d{2})", fname, re.IGNORECASE)
    if not m:
        return None, None
    yr, mo, dy, hh, mm, ss = m.groups()
    dt_str = f"{yr}-{mo}-{dy} {hh}:{mm}:{ss}"
    return int(hh), dt_str

# ── EXIF HELPERS ───────────────────────────────────────────────────────────────

def get_exif_fields(image_path: str) -> dict:
    """Read EXIF once and return model, hour, and formatted datetime string.
    Returns: {'model': str|None, 'hour': int|None, 'datetime_str': str|None}"""
    result = {"model": None, "hour": None, "datetime_str": None}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            img = Image.open(image_path)
            exif = img._getexif()
        if not exif:
            return result
        for tag_id, val in exif.items():
            name = TAGS.get(tag_id)
            if name == "Model":
                result["model"] = str(val).strip()
            elif name == "DateTimeOriginal" and result["hour"] is None:
                # EXIF format: "YYYY:MM:DD HH:MM:SS"
                try:
                    raw = str(val)   # e.g. "2026:03:18 11:00:03"
                    date_part, time_part = raw.split()
                    yr, mo, dy = date_part.split(":")
                    result["hour"]         = int(time_part.split(":")[0])
                    result["datetime_str"] = f"{yr}-{mo}-{dy} {time_part}"
                except Exception:
                    pass
    except Exception:
        pass
    return result

# ── LABEL STUDIO URL ───────────────────────────────────────────────────────────

def path_to_ls_url(abs_path: str) -> str:
    """Convert an absolute image path to an HTTP server URL.
    Assumes the server is started from the parent of DATASET_ROOT:
      cd C:\\Users\\user\\Desktop\\data && python -m http.server 8080
    """
    # rel path from Desktop/data → e.g. "organized/ua-arc/bolo/img_xxx.jpg"
    data_root = os.path.dirname(DATASET_ROOT)
    rel = os.path.relpath(abs_path, data_root).replace("\\", "/")
    return f"{IMAGE_SERVER_URL}/{rel}"

# ── DATASET FINGERPRINT ────────────────────────────────────────────────────────

def compute_fingerprint(image_paths: list) -> str:
    """SHA-256 (first 16 hex) of the sorted list of relative image paths.
    Changes if images are added, removed, or renamed — useful for detecting
    dataset drift between script runs."""
    sorted_rel = sorted(
        os.path.relpath(p, DATASET_ROOT).replace("\\", "/")
        for p in image_paths
    )
    digest = hashlib.sha256("\n".join(sorted_rel).encode()).hexdigest()
    return digest[:16]

# ── TASK BUILDER ───────────────────────────────────────────────────────────────

def build_task(image_path: str, location: str, species: str) -> dict:
    fname  = os.path.basename(image_path)

    # ── camera + EXIF datetime (single read) ────────────────
    exif = get_exif_fields(image_path)
    if exif["model"] is None:
        camera = NO_EXIF_CAMERA
        is_rpi = True
    else:
        camera = EXIF_MODEL_TO_CAMERA.get(exif["model"], f"unknown__{exif['model']}")
        is_rpi = False

    # ── weather ─────────────────────────────────────────────
    weather_prefill = "rainy" if location in RAIN_LOCATIONS else None

    # ── capture datetime: filename first, EXIF fallback ─────
    fn_hour, fn_dt = extract_datetime_from_filename(fname)
    if fn_hour is not None:
        hour, capture_datetime, capture_source = fn_hour, fn_dt, "filename"
    elif exif["hour"] is not None:
        hour, capture_datetime, capture_source = exif["hour"], exif["datetime_str"], "exif"
    else:
        hour, capture_datetime, capture_source = None, None, "unknown"

    tod_prefill = hour_to_time_of_day(hour) if hour is not None else None

    # ── Label Studio predictions (pre-filled choices) ────────
    results = []

    def add(from_name, choices):
        results.append({
            "id":        f"prefill_{from_name}",
            "type":      "choices",
            "from_name": from_name,
            "to_name":   "image",
            "value":     {"choices": choices},
        })

    add("camera", [camera])
    if weather_prefill:
        add("weather", [weather_prefill])
    if tod_prefill:
        add("time_of_day", [tod_prefill])
    # primary_part and environment are always manual — no prefill

    return {
        "data": {
            "image":            path_to_ls_url(image_path),
            "location":         location,
            "species":          species,
            "filename":         fname,
            # capture metadata — shown in Label Studio info panel
            "capture_datetime": capture_datetime or "—",
            "capture_source":   capture_source,      # filename | exif | unknown
            # pre-fill values — shown in Label Studio info panel for verification
            "camera_prefill":   camera,
            "tod_prefill":      tod_prefill   or "—",
            "weather_prefill":  weather_prefill or "—",
            # internal flags for downstream scripts
            "is_rpi":           is_rpi,
        },
        "predictions": [{
            "model_version": "auto-prefill-v1",
            "score":          1.0,
            "result":         results,
        }],
    }

# ── LABEL STUDIO XML CONFIG ────────────────────────────────────────────────────

LS_CONFIG_XML = """\
<View>

  <!-- ═══ Image viewer ═══════════════════════════════════════════════════════ -->
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>

  <!-- ═══ Metadata panel ═══════════════════════════════════════════════════ -->
  <View style="background:#f8f9fa; border:1px solid #dee2e6; border-radius:6px;
               padding:8px 12px; margin:6px 0 10px 0; font-size:12px;">

    <View style="display:flex; gap:24px; flex-wrap:wrap; margin-bottom:4px;">
      <Header value="📍 $location"/>
      <Header value="🌿 $species"/>
      <Header value="🗂 $filename"/>
    </View>

    <View style="display:flex; gap:24px; flex-wrap:wrap; margin-top:4px;
                 padding-top:4px; border-top:1px solid #dee2e6;">
      <Header value="📅 $capture_datetime"/>
      <Header value="⏱ source: $capture_source"/>
    </View>

    <View style="display:flex; gap:24px; flex-wrap:wrap; margin-top:4px;
                 padding-top:4px; border-top:1px solid #dee2e6; color:#6c757d;">
      <Header value="Pre-filled → camera: $camera_prefill"/>
      <Header value="time_of_day: $tod_prefill"/>
      <Header value="weather: $weather_prefill"/>
    </View>

  </View>

  <!-- ═══ RPi timestamp warning ════════════════════════════════════════════ -->
  <!-- Shown only when camera = rpicam_3 is selected -->
  <View visibleWhen="choice-selected"
        whenTagName="camera"
        whenChoiceValue="rpicam_3"
        style="background:#fff3cd; border:1px solid #ffc107;
               border-radius:4px; padding:8px; margin-bottom:10px;">
    <Header value="⚠️  RPi Camera — no real-time clock.
Pre-filled time_of_day may be inaccurate.
Please verify from image: brightness, shadow direction, sky colour."/>
  </View>

  <!-- ═══ Camera ════════════════════════════════════════════════════════════ -->
  <Header value="Camera"/>
  <Choices name="camera" toName="image" choice="single"
           required="true" showInline="true">
    <Choice value="rpicam_3"      style="background:#ffcccc"/>
    <Choice value="iphone_12"/>
    <Choice value="redminote_13"/>
    <Choice value="galaxy_a05s"/>
  </Choices>

  <!-- ═══ Primary plant part ════════════════════════════════════════════════ -->
  <Header value="Primary Plant Part  (what fills most of the frame)"/>
  <Choices name="primary_part" toName="image" choice="single"
           required="true" showInline="true">
    <Choice value="leaf"/>
    <Choice value="node"/>
    <Choice value="internode_cluster"/>
    <Choice value="whole"/>
  </Choices>

  <!-- ═══ Weather ═══════════════════════════════════════════════════════════ -->
  <Header value="Weather  (what the sky looks like)"/>
  <Choices name="weather" toName="image" choice="single"
           required="true" showInline="true">
    <Choice value="sunny"/>
    <Choice value="partly_cloudy"/>
    <Choice value="overcast"/>
    <Choice value="rainy"/>
    <Choice value="unclear"  style="background:#eeeeee"/>
  </Choices>

  <!-- ═══ Environment ═══════════════════════════════════════════════════════ -->
  <Header value="Environment  (where the plant is situated)"/>
  <Choices name="environment" toName="image" choice="single"
           required="true" showInline="true">
    <Choice value="shaded"   hint="Dense canopy / heavy shadow overhead"/>
    <Choice value="partial"  hint="Forest edge / dappled light"/>
    <Choice value="open"     hint="Full sky visible, no overhead obstruction"/>
    <Choice value="unclear"  style="background:#eeeeee"/>
  </Choices>

  <!-- ═══ Time of day ════════════════════════════════════════════════════════ -->
  <Header value="Time of Day  (morning 5–10h · midday 10–14h · afternoon 14–18h · evening 18h+)"/>
  <Choices name="time_of_day" toName="image" choice="single"
           required="true" showInline="true">
    <Choice value="morning"/>
    <Choice value="midday"/>
    <Choice value="afternoon"/>
    <Choice value="evening"/>
  </Choices>

</View>
"""

# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Remove previous tasks + manifest files (keep only latest) ──
    for fname in os.listdir(OUTPUT_DIR):
        if (fname.startswith("tasks_") and fname.endswith(".json")) or \
           (fname.startswith("manifest_") and fname.endswith(".txt")):
            os.remove(os.path.join(OUTPUT_DIR, fname))

    print(f"Scanning {DATASET_ROOT} ...")
    image_paths, tasks, errors = [], [], []

    for location in sorted(os.listdir(DATASET_ROOT)):
        loc_path = os.path.join(DATASET_ROOT, location)
        # Skip dotfolders (e.g. .cache) — not real locations.
        if not os.path.isdir(loc_path) or location.startswith("."):
            continue
        for species in sorted(os.listdir(loc_path)):
            sp_path = os.path.join(loc_path, species)
            if not os.path.isdir(sp_path) or species.startswith("."):
                continue
            for fname in sorted(os.listdir(sp_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                fpath = os.path.join(sp_path, fname)
                image_paths.append(fpath)
                try:
                    tasks.append(build_task(fpath, location, species))
                except Exception as e:
                    errors.append(f"{fpath}: {e}")

    fingerprint = compute_fingerprint(image_paths)

    # ── tasks JSON ──────────────────────────────────────────
    tasks_file = os.path.join(OUTPUT_DIR, f"tasks_{ts}.json")
    with open(tasks_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    # ── config XML ──────────────────────────────────────────
    config_file = os.path.join(OUTPUT_DIR, "config.xml")
    with open(config_file, "w", encoding="utf-8") as f:
        f.write(LS_CONFIG_XML)

    # ── stats for manifest ──────────────────────────────────
    n_rpi          = sum(1 for t in tasks if t["data"]["is_rpi"])
    n_rain_auto    = sum(1 for t in tasks if t["data"]["weather_prefill"] == "rainy")
    n_tod_auto     = sum(1 for t in tasks if t["data"]["tod_prefill"])
    n_locations    = len({t["data"]["location"] for t in tasks})
    n_species      = len({t["data"]["species"]  for t in tasks})

    cam_counts: dict = {}
    for t in tasks:
        c = t["data"]["camera_prefill"]
        cam_counts[c] = cam_counts.get(c, 0) + 1

    # ── manifest ────────────────────────────────────────────
    manifest_lines = [
        "Label Studio Task Generation Manifest",
        "======================================",
        f"Generated         : {datetime.datetime.now().isoformat()}",
        f"Script            : generate_labelstudio_tasks.py",
        f"Dataset version   : {DATASET_VERSION}",
        "",
        "Dataset",
        "-------",
        f"Root              : {DATASET_ROOT}",
        f"Total images      : {len(tasks):>5}  (expected {EXPECTED_IMAGES})",
        f"Locations         : {n_locations:>5}  (expected {EXPECTED_LOCATIONS})",
        f"Species           : {n_species:>5}",
        f"Fingerprint       : {fingerprint}  "
        f"(SHA-256 of sorted relative paths, first 16 hex)",
        "",
        "Pre-filled fields",
        "-----------------",
        f"camera            : {len(tasks)}/{len(tasks)} images  (EXIF model / no-EXIF=RPi)",
        f"weather (rainy)   : {n_rain_auto}/{len(tasks)} images  (folder name contains 'rain')",
        f"time_of_day       : {n_tod_auto}/{len(tasks)} images  (filename timestamp)",
        "",
        "Camera distribution",
        "-------------------",
        *[f"  {cam:<28} {cnt:>4} images" for cam, cnt
          in sorted(cam_counts.items(), key=lambda x: -x[1])],
        "",
        "Still needs manual labeling per image",
        "--------------------------------------",
        f"  primary_part    : all {len(tasks)} images",
        f"  environment     : all {len(tasks)} images",
        f"  weather         : {len(tasks) - n_rain_auto} images  (non-rain locations)",
        f"  time_of_day     : verify all — RPi timestamps unreliable (no RTC)",
        "",
        "Output files",
        "------------",
        f"  {tasks_file}",
        f"  {config_file}",
    ]

    if errors:
        manifest_lines += ["", f"Errors ({len(errors)})", "------",
                           *[f"  {e}" for e in errors]]

    if len(tasks) != EXPECTED_IMAGES:
        manifest_lines += [
            "",
            f"⚠️  WARNING: found {len(tasks)} images, expected {EXPECTED_IMAGES}.",
            "   If the dataset changed, update DATASET_VERSION and EXPECTED_* constants.",
        ]

    manifest_body = "\n".join(manifest_lines)
    manifest_file = os.path.join(OUTPUT_DIR, f"manifest_{ts}.txt")
    with open(manifest_file, "w", encoding="utf-8") as f:
        f.write(manifest_body)

    print(manifest_body)
    print(f"\nFiles written:")
    print(f"  {tasks_file}")
    print(f"  {config_file}")
    print(f"  {manifest_file}")


if __name__ == "__main__":
    main()
