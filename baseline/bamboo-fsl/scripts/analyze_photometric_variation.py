"""Characterize inter-device photometric variation across the bamboo dataset.

For each image:
  1. Attempt EXIF extraction (Make, Model, ExposureTime, FNumber, ISO,
     WhiteBalance, BrightnessValue, ExposureCompensation, ColorSpace).
  2. Fall back to pixel-level color statistics when EXIF is absent or sparse:
     mean and std of each channel in RGB and LAB color spaces.

Aggregates per collection site and per device model, then outputs:
  - Console table: per-device mean +/- std for each statistic
  - Inter-device range (max - min) across all devices
  - Site-to-device mapping
  - CSV with inter-device variation ranges (usable as augmentation bounds)
  - Figure: per-channel LAB mean per site with error bars, colored by device

Usage (from bamboo-fsl root)::

    python scripts/analyze_photometric_variation.py
    python scripts/analyze_photometric_variation.py \\
        --annotated-json results/annotated.json \\
        --organized-root "C:/Users/user/Desktop/data/organized" \\
        --output-dir results/photometric_analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

SCRIPT_DIR   = Path(__file__).resolve().parent
FSL_DIR      = SCRIPT_DIR.parent
DEFAULT_JSON = FSL_DIR / "results" / "annotated.json"
DEFAULT_ROOT = Path(r"C:\Users\user\Desktop\data\organized")
DEFAULT_OUT  = FSL_DIR / "results" / "photometric_analysis"

# ---------------------------------------------------------------------------
# EXIF tag IDs we care about
# ---------------------------------------------------------------------------
EXIF_WANTED = {
    271:  "Make",
    272:  "Model",
    33434: "ExposureTime",
    33437: "FNumber",
    34855: "ISO",
    41987: "WhiteBalance",       # 0=auto, 1=manual
    37379: "BrightnessValue",
    37380: "ExposureCompensation",
    40961: "ColorSpace",         # 1=sRGB, 65535=uncalibrated
    # Color temperature is rarely present; try Light Source (20) as proxy
    20:   "LightSource",
}


def _extract_exif(img: Image.Image) -> Dict[str, object]:
    """Return a dict of EXIF fields we care about; empty dict if none."""
    try:
        raw = img._getexif()  # returns None for non-JPEG or missing EXIF
    except Exception:
        raw = None
    if not raw:
        return {}
    out: Dict[str, object] = {}
    for tag_id, value in raw.items():
        name = EXIF_WANTED.get(tag_id)
        if name is None:
            continue
        # IFDRational -> float
        try:
            value = float(value)
        except (TypeError, ValueError):
            pass
        out[name] = value
    return out


# ---------------------------------------------------------------------------
# LAB conversion (skimage preferred, manual fallback)
# ---------------------------------------------------------------------------
try:
    from skimage.color import rgb2lab as _skimage_rgb2lab
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

try:
    import cv2 as _cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def _to_lab(rgb_array: np.ndarray) -> np.ndarray:
    """Convert HxWx3 uint8 RGB array to HxWx3 float32 LAB."""
    if _HAS_SKIMAGE:
        return _skimage_rgb2lab(rgb_array).astype(np.float32)
    if _HAS_CV2:
        bgr = _cv2.cvtColor(rgb_array, _cv2.COLOR_RGB2BGR)
        lab = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2LAB).astype(np.float32)
        # OpenCV LAB: L in [0,255], a/b in [0,255] centered at 128
        lab[:, :, 0] = lab[:, :, 0] * 100.0 / 255.0
        lab[:, :, 1] = lab[:, :, 1] - 128.0
        lab[:, :, 2] = lab[:, :, 2] - 128.0
        return lab
    # Minimal pure-numpy sRGB->XYZ->LAB
    rgb_f = rgb_array.astype(np.float32) / 255.0
    mask = rgb_f > 0.04045
    rgb_lin = np.where(mask, ((rgb_f + 0.055) / 1.055) ** 2.4, rgb_f / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = rgb_lin @ M.T
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    eps = 0.008856
    kap = 903.3
    xyz_f = np.where(xyz > eps, xyz ** (1.0 / 3.0), (kap * xyz + 16.0) / 116.0)
    L = 116.0 * xyz_f[..., 1] - 16.0
    a = 500.0 * (xyz_f[..., 0] - xyz_f[..., 1])
    b = 200.0 * (xyz_f[..., 1] - xyz_f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-image stats
# ---------------------------------------------------------------------------
def _pixel_stats(img: Image.Image) -> Dict[str, float]:
    """Compute mean/std for R,G,B and L,a,b channels."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    lab = _to_lab(arr)
    stats: Dict[str, float] = {}
    for i, ch in enumerate(["R", "G", "B"]):
        stats[f"rgb_{ch}_mean"] = float(arr[..., i].mean())
        stats[f"rgb_{ch}_std"]  = float(arr[..., i].std())
    for i, ch in enumerate(["L", "a", "b"]):
        stats[f"lab_{ch}_mean"] = float(lab[..., i].mean())
        stats[f"lab_{ch}_std"]  = float(lab[..., i].std())
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotated-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--organized-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Cap total images processed (for quick testing)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load annotated.json -> list of (path, location, device)
    # ------------------------------------------------------------------
    print(f"Loading {args.annotated_json} ...")
    with open(args.annotated_json, encoding="utf-8") as f:
        tasks = json.load(f)

    records = []
    missing = 0
    for task in tasks:
        d = task.get("data", {})
        location = d.get("location", "")
        species  = d.get("species", "")
        filename = d.get("filename", "")
        device   = d.get("camera_prefill", "unknown")
        if not (location and species and filename):
            continue
        path = args.organized_root / location / species / filename
        if not path.exists():
            missing += 1
            continue
        records.append({"path": path, "location": location,
                         "species": species, "device": device})

    print(f"  {len(records):,} images found on disk ({missing} missing)")
    if args.max_images:
        records = records[: args.max_images]
        print(f"  Capped to {len(records)} for testing")

    # ------------------------------------------------------------------
    # Process images
    # ------------------------------------------------------------------
    # rows keyed by device and by location
    device_rows: Dict[str, List[Dict]] = defaultdict(list)
    site_rows:   Dict[str, List[Dict]] = defaultdict(list)
    site_device: Dict[str, set] = defaultdict(set)

    exif_fields = list(EXIF_WANTED.values())
    pixel_fields = (
        [f"rgb_{c}_{s}" for c in "RGB" for s in ("mean", "std")] +
        [f"lab_{c}_{s}" for c in ["L", "a", "b"] for s in ("mean", "std")]
    )

    n = len(records)
    t0 = time.time()
    print(f"\nProcessing {n:,} images ...")
    for i, rec in enumerate(records):
        if i % 100 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (n - i) / rate if rate > 0 else 0
            print(f"  [{i:>4}/{n}] elapsed={elapsed:.0f}s  rate={rate:.1f} img/s  eta={eta:.0f}s")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                img = Image.open(rec["path"])
                # EXIF lives in the JPEG header — readable before full decode.
                exif = _extract_exif(img)
                # draft() tells PIL's JPEG decoder to use 1/2-1/8 DCT scaling
                # instead of decoding at full resolution then resizing.
                img.draft("RGB", (256, 256))
                img.load()
                pix = _pixel_stats(img)
        except Exception as e:
            print(f"\n  [SKIP] {rec['path'].name}: {e}")
            continue
        row  = {**exif, **pix,
                "location": rec["location"],
                "device":   rec["device"],
                "species":  rec["species"],
                "filename": rec["path"].name}

        device_rows[rec["device"]].append(row)
        site_rows[rec["location"]].append(row)
        site_device[rec["location"]].add(rec["device"])

    print(f"\n  Done. Processed {sum(len(v) for v in device_rows.values()):,} images.\n")

    # ------------------------------------------------------------------
    # Site-to-device mapping
    # ------------------------------------------------------------------
    print("=== Site -> Device mapping ===")
    for loc in sorted(site_device):
        print(f"  {loc:<35} {', '.join(sorted(site_device[loc]))}")

    # ------------------------------------------------------------------
    # Per-device aggregates
    # ------------------------------------------------------------------
    print("\n=== Per-device color statistics (pixel fields) ===")
    dev_agg: Dict[str, Dict[str, tuple]] = {}
    for dev, rows in sorted(device_rows.items()):
        dev_agg[dev] = {}
        for field in pixel_fields:
            vals = [r[field] for r in rows if field in r]
            if vals:
                dev_agg[dev][field] = (np.mean(vals), np.std(vals))

    # Print table header
    col_w = 28
    header_fields = [f"lab_{c}_mean" for c in ["L", "a", "b"]] + \
                    [f"rgb_{c}_mean" for c in "RGB"]
    print(f"  {'Device':<22}", end="")
    for f in header_fields:
        print(f"  {f:<26}", end="")
    print(f"  {'N':>6}")
    print("  " + "-" * (22 + len(header_fields) * 28 + 8))

    for dev in sorted(dev_agg):
        n_dev = len(device_rows[dev])
        print(f"  {dev:<22}", end="")
        for f in header_fields:
            if f in dev_agg[dev]:
                mu, sd = dev_agg[dev][f]
                print(f"  {mu:7.2f} ± {sd:6.2f}         ", end="")
            else:
                print(f"  {'N/A':<26}", end="")
        print(f"  {n_dev:>6}")

    # ------------------------------------------------------------------
    # Inter-device ranges -> CSV
    # ------------------------------------------------------------------
    print("\n=== Inter-device variation ranges (augmentation bounds) ===")
    csv_rows = []
    for field in pixel_fields:
        device_means = []
        for dev, agg in dev_agg.items():
            if field in agg:
                device_means.append(agg[field][0])
        if len(device_means) < 2:
            continue
        lo, hi = min(device_means), max(device_means)
        rng = hi - lo
        csv_rows.append({"stat": field, "min_device_mean": lo,
                          "max_device_mean": hi, "range": rng,
                          "suggested_aug_half_range": rng / 2})
        print(f"  {field:<22}  range={rng:7.2f}  ({lo:.2f} -> {hi:.2f})")

    csv_path = args.output_dir / "inter_device_variation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\n  CSV saved -> {csv_path}")

    # ------------------------------------------------------------------
    # EXIF summary per device
    # ------------------------------------------------------------------
    exif_summary_fields = ["ExposureTime", "FNumber", "ISO",
                           "BrightnessValue", "ExposureCompensation"]
    print("\n=== EXIF summary per device ===")
    for dev, rows in sorted(device_rows.items()):
        n_exif = sum(1 for r in rows if any(f in r for f in exif_summary_fields))
        print(f"  {dev} ({len(rows)} imgs, {n_exif} with EXIF):")
        for ef in exif_summary_fields:
            vals = [r[ef] for r in rows if ef in r and isinstance(r[ef], (int, float))]
            if vals:
                print(f"    {ef:<25} mean={np.mean(vals):.3f}  "
                      f"std={np.std(vals):.3f}  "
                      f"[{min(vals):.3f}, {max(vals):.3f}]")
            else:
                print(f"    {ef:<25} no data")

    # ------------------------------------------------------------------
    # Visualization: per-site LAB means with error bars, colored by device
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("\n[WARN] matplotlib not available — skipping figure.")
        return

    # Device -> color palette
    devices = sorted(device_rows.keys())
    palette = plt.cm.tab10.colors
    dev_color = {d: palette[i % len(palette)] for i, d in enumerate(devices)}

    # Build per-site arrays
    sites = sorted(site_rows.keys())
    lab_channels = ["L", "a", "b"]
    fig, axes = plt.subplots(3, 1, figsize=(max(14, len(sites) * 0.5), 11),
                             sharex=True)
    fig.suptitle("Per-site LAB color statistics\n(error bars = ±1 std across images; "
                 "bar color = device)", fontsize=12)

    x = np.arange(len(sites))
    bar_w = 0.65

    for ax_i, ch in enumerate(lab_channels):
        ax = axes[ax_i]
        field_mean = f"lab_{ch}_mean"
        field_std  = f"lab_{ch}_std"

        means, stds, colors = [], [], []
        for site in sites:
            rows = site_rows[site]
            vals = [r[field_mean] for r in rows if field_mean in r]
            vstd = [r[field_std]  for r in rows if field_std  in r]
            means.append(np.mean(vals) if vals else 0.0)
            stds.append(np.mean(vstd)  if vstd else 0.0)
            # Color by primary device (most common at this site)
            devs_at_site = [r["device"] for r in rows]
            primary = max(set(devs_at_site), key=devs_at_site.count)
            colors.append(dev_color[primary])

        bars = ax.bar(x, means, width=bar_w, color=colors,
                      yerr=stds, capsize=3, error_kw={"linewidth": 0.8})
        ax.set_ylabel(f"LAB {ch}", fontsize=10)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.tick_params(axis="y", labelsize=8)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(sites, rotation=55, ha="right", fontsize=7)

    legend_handles = [
        mpatches.Patch(color=dev_color[d], label=d) for d in devices
    ]
    fig.legend(handles=legend_handles, loc="upper right",
               fontsize=8, title="Device", title_fontsize=8)

    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig_path = args.output_dir / "lab_per_site.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Figure saved -> {fig_path}")


if __name__ == "__main__":
    main()
