# Label Studio Annotation Setup

Dataset: **bamboo species — 2,112 images, 37 locations, 13 species**
Version: `organized_2112img_37loc_13species`

---

## Files in this folder

| File | Purpose |
|---|---|
| `tasks_<timestamp>.json` | Import file for Label Studio — one task per image with pre-filled values |
| `config.xml` | Labeling interface — paste into Label Studio project settings |
| `manifest_<timestamp>.txt` | Generation record + dataset fingerprint |
| `README.md` | This file |

Only the **latest** `tasks_*.json` and `manifest_*.txt` are kept. Re-running the generator replaces them automatically.

---

## Quick Start (every session)

Two terminals needed — both must stay open while labeling.

**Terminal 1 — image server** (serve images to Label Studio):
```
cd C:\Users\user\Desktop\data
python -m http.server 8080
```

**Terminal 2 — Label Studio:**
```
label-studio
```

Then open `http://localhost:8080` → Label Studio in your browser (usually `http://localhost:8080` is already taken by the image server — Label Studio opens on a different port, typically `http://localhost:8081` or `http://localhost:8080` depending on your install; check the terminal output for the correct URL).

> **Note:** Label Studio and the image server use different ports. Typical setup:
> - Image server: `http://localhost:8080`
> - Label Studio UI: `http://localhost:8081` (or whichever port Label Studio prints)

---

## First-Time Project Setup

Do this **once** when creating a new Label Studio project.

### Step 1 — Create a project
1. Open Label Studio in browser
2. Click **Create Project**
3. Give it a name (e.g. `bamboo-annotation`)
4. Skip the data import step for now — click through to the project

### Step 2 — Set the labeling interface
1. Go to **Settings → Labeling Interface**
2. Switch to **Code** tab
3. Open `label_studio/config.xml` in a text editor, copy everything
4. Paste into the code box → **Save**

### Step 3 — Import tasks
1. Go to your project → click **Import**
2. Upload `label_studio/tasks_<timestamp>.json`
3. Click **Import** — all 2,112 tasks will appear

Images load from the HTTP server started in Terminal 1. If images show as broken, check the image server is running at port 8080.

---

## Metadata panel (shown above every image)

Each task displays a grey info panel with three rows before the labeling controls:

```
📍 <location>   🌿 <species>   🗂 <filename>
📅 <capture_datetime>   ⏱ source: <filename|exif|unknown>
Pre-filled → camera: <value>   time_of_day: <value>   weather: <value>
```

- **capture_datetime** — the actual timestamp extracted from the filename or EXIF. Use this to verify the pre-filled `time_of_day` bin makes sense (e.g. 10:52 → midday ✓).
- **source** — where the datetime came from: `filename` (encoded in the name), `exif` (from EXIF DateTimeOriginal), or `unknown`.
- **Pre-filled row** — shows exactly what was auto-assigned so you know what to verify vs what to fill from scratch. `—` means nothing was auto-assigned for that tag.

---

## What is pre-filled vs manual

| Tag | Pre-filled? | Source |
|---|---|---|
| `camera` | ✅ All 2,112 | EXIF model; no-EXIF images → `rpicam_3` |
| `time_of_day` | ✅ All 2,112 | Filename timestamp; sequential-name images → EXIF DateTime |
| `weather` | ✅ 100 images | Folder name contains "rain" → `rainy` |
| `primary_part` | ❌ Manual | Always manual |
| `environment` | ❌ Manual | Always manual |

Pre-filled values load as **predictions** — they appear selected but can be overridden. Always verify them, especially `time_of_day` on RPi images (warning banner will appear).

---

## Labeling Guide

### Camera
Auto-assigned — just confirm or correct.

| Value | Device |
|---|---|
| `rpicam_3` | Raspberry Pi Camera Module 3 |
| `iphone_12` | Apple iPhone 12 |
| `redminote_13` | Xiaomi Redmi Note 13 (Kent / Lovely / Frelyn) |
| `galaxy_a05s` | Samsung Galaxy A05s |

### Primary Plant Part
What fills **most** of the frame.

| Value | Meaning |
|---|---|
| `leaf` | Leaf or foliage is the dominant subject |
| `node` | The joint/ring where branches attach to the culm |
| `internode_cluster` | The culm segment(s) between nodes |
| `whole` | Whole plant or clump visible |

### Weather
What the sky looks like in the image.

| Value | When to use |
|---|---|
| `sunny` | Harsh shadows, blue sky, direct sunlight |
| `partly_cloudy` | Mix of sun and clouds, softer shadows |
| `overcast` | Flat diffuse light, grey/white sky |
| `rainy` | Wet leaves/ground, rain visible or implied |
| `unclear` | Close-up shot, sky not visible, cannot determine |

### Environment
Where the plant is physically situated.

| Value | When to use |
|---|---|
| `shaded` | Dense canopy or heavy shadow overhead |
| `partial` | Forest edge, dappled light, some overhead cover |
| `open` | Full sky visible, no overhead obstruction |
| `unclear` | Cannot determine from the image |

### Time of Day
Based on **image appearance**, not just the pre-filled value.

| Value | Hour range | Visual cues |
|---|---|---|
| `morning` | 05:00 – 09:59 | Warm low-angle light, long shadows |
| `midday` | 10:00 – 13:59 | Bright, short shadows, high contrast |
| `afternoon` | 14:00 – 17:59 | Warm light returning, shadows lengthening |
| `evening` | 18:00 + | Golden/dim light, long shadows |

> ⚠️ **RPi images:** A warning banner appears when `camera = rpicam_3`. The pre-filled `time_of_day` may be wrong (RPi has no real-time clock). Always verify from the image.

---

## Exporting Labels

When annotation is complete (or at any checkpoint):

1. Go to your project in Label Studio
2. Click **Export**
3. Choose **JSON** format
4. Save as `label_studio/annotations_<date>.json`

The exported JSON contains all task data + final label choices per image. This file is the input to the stratified experiment analysis scripts.

---

## Re-generating Tasks (if dataset changes)

If images are added, removed, or renamed:

```
cd C:\Users\user\Desktop\School\4TH YEAR - 1ST SEM\RESEARCH\research_ai\baseline\bamboo-fsl
python scripts/generate_labelstudio_tasks.py
```

The script:
- Deletes the old `tasks_*.json` and `manifest_*.txt`
- Writes new files with a fresh timestamp
- Prints a manifest including a **dataset fingerprint** (SHA-256 of sorted image paths)

If the fingerprint matches the previous manifest, the dataset is unchanged. If it differs, re-import the new tasks file into Label Studio.

> **Note:** Re-importing into an existing Label Studio project will add the new tasks but will not carry over annotations already done on previously imported tasks. Export your annotations first before re-importing.

---

## Generating Tasks Script

Script location: `scripts/generate_labelstudio_tasks.py`

Key constants at the top (edit if anything changes):

```python
DATASET_ROOT      = r"C:\Users\user\Desktop\data\organized"
IMAGE_SERVER_URL  = "http://localhost:8080"   # change if using a different port
DATASET_VERSION   = "organized_2112img_37loc_13species"
EXPECTED_IMAGES   = 2112
EXPECTED_LOCATIONS = 37
```
