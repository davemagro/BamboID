"""
Generate dataset distribution figures for thesis Section 3.1.3.
Produces three figures:
  - dataset_dist_species.png   : images per species (horizontal bar)
  - dataset_dist_parts.png     : images per morphological part (bar)
  - dataset_dist_devices.png   : images per capture device (bar)
  - dataset_dist_overview.png  : combined 2x2 panel (species + part + device + species×part stacked)
"""

import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
ANNOTATED = os.path.join(ROOT, "results", "annotated.json")
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── display name maps ─────────────────────────────────────────────────────────
SPECIES_LABELS = {
    "bolo":              "Bolo",
    "tinik":             "Kawayan Tinik",
    "botong":            "Botong",
    "bangto":            "Bangto",
    "budha":             "Buddha Belly",
    "yellow-tiring":     "Yellow Tiring",
    "green-tiring":      "Green Tiring",
    "chinese-bamboo":    "Chinese Bamboo",
    "bagacay":           "Bagacay",
    "bayug":             "Bayug",
    "golden-bamboo":     "Golden Bamboo",
    "unknown-species-1": "Unlabeled Species 1",
    "unlabeled-species-1": "Unlabeled Species 1",
    "unknown-species-3": "Unlabeled Species 2",
    "unlabeled-species-2": "Unlabeled Species 2",
    "unlabeled-species-3": "Unlabeled Species 2",
}

PART_LABELS = {
    "leaf":               "Leaf",
    "internode":          "Internode",
    "internode_cluster":  "Internode",
    "node":               "Node",
    "whole":              "Whole",
}

DEVICE_LABELS = {
    "rpicam_3":     "RPi Cam 3",
    "iphone_12":    "iPhone 12",
    "redminote_12": "Redmi Note 12",
    "redminote_13": "Redmi Note 13",
    "galaxy_a05s":  "Galaxy A05s",
}

# ── thesis style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 150,
})

BLUE   = "#2B6CB0"
GREENS = ["#276749", "#38A169", "#68D391", "#9AE6B4"]
PURPLES = ["#553C9A", "#805AD5", "#B794F4", "#D6BCFA", "#E9D8FD"]

# ── parse annotated.json ──────────────────────────────────────────────────────
with open(ANNOTATED, encoding="utf-8") as f:
    records = json.load(f)

species_counts = Counter()
part_counts    = Counter()
device_counts  = Counter()
species_part   = defaultdict(Counter)   # species → part → count

for rec in records:
    sp = rec["data"].get("species", "unknown")
    sp_label = SPECIES_LABELS.get(sp, sp.replace("-", " ").title())

    # primary_part from annotation choices
    part = None
    device = None
    for ann in rec.get("annotations", []):
        for r in ann.get("result", []):
            name = r.get("from_name", "")
            choices = r.get("value", {}).get("choices", [])
            if not choices:
                continue
            if name == "primary_part":
                raw = choices[0]
                part = PART_LABELS.get(raw, raw.replace("_", " ").title())
            elif name == "camera":
                raw = choices[0]
                device = DEVICE_LABELS.get(raw, raw)

    species_counts[sp_label] += 1
    if part:
        part_counts[part] += 1
        species_part[sp_label][part] += 1
    if device:
        device_counts[device] += 1

total = sum(species_counts.values())
print(f"Total images parsed: {total}")
print(f"Species: {dict(species_counts)}")
print(f"Parts:   {dict(part_counts)}")
print(f"Devices: {dict(device_counts)}")

# ── figure 1: images per species (horizontal bar) ────────────────────────────
species_sorted = sorted(species_counts.items(), key=lambda x: x[1])
labels, vals = zip(*species_sorted)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(labels, vals, color=BLUE, height=0.6)
ax.set_xlabel("Number of Images")
ax.set_title("Dataset Distribution by Species", fontweight="bold", pad=12)
ax.set_xlim(0, max(vals) * 1.18)
for bar, v in zip(bars, vals):
    ax.text(v + 4, bar.get_y() + bar.get_height() / 2,
            str(v), va="center", ha="left", fontsize=13)
ax.spines["left"].set_visible(False)
ax.tick_params(left=False)
fig.tight_layout()
out = os.path.join(OUT_DIR, "dataset_dist_species.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# ── figure 2: images per morphological part ──────────────────────────────────
part_order = ["Leaf", "Internode", "Node", "Whole"]
part_vals  = [part_counts.get(p, 0) for p in part_order]

fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(part_order, part_vals, color=GREENS[:len(part_order)], width=0.5)
ax.set_ylabel("Number of Images")
ax.set_title("Distribution by Morphological Part", fontweight="bold", pad=12)
ax.set_ylim(0, max(part_vals) * 1.18)
for bar, v in zip(bars, part_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 8,
            str(v), ha="center", va="bottom", fontsize=13)
fig.tight_layout()
out = os.path.join(OUT_DIR, "dataset_dist_parts.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# ── figure 3: images per capture device ──────────────────────────────────────
device_order = ["RPi Cam 3", "iPhone 12", "Redmi Note 12", "Redmi Note 13", "Galaxy A05s"]
device_vals  = [device_counts.get(d, 0) for d in device_order]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(device_order, device_vals, color=PURPLES[:len(device_order)], width=0.5)
ax.set_ylabel("Number of Images")
ax.set_title("Distribution by Capture Device", fontweight="bold", pad=12)
ax.set_ylim(0, max(device_vals) * 1.18)
ax.set_xticks(range(len(device_order)))
ax.set_xticklabels(device_order, rotation=25, ha="right", fontsize=13)
for bar, v in zip(bars, device_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 5,
            str(v), ha="center", va="bottom", fontsize=13)
fig.tight_layout()
out = os.path.join(OUT_DIR, "dataset_dist_devices.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# ── figure 4: stacked bar — part breakdown per species ───────────────────────
species_order = [l for l, _ in sorted(species_counts.items(), key=lambda x: x[1], reverse=True)]
part_colors   = {"Leaf": "#38A169", "Internode": "#2B6CB0", "Node": "#D69E2E", "Whole": "#C53030"}

fig, ax = plt.subplots(figsize=(11, 6))
bottoms = np.zeros(len(species_order))
for part in part_order:
    vals_p = [species_part[sp].get(part, 0) for sp in species_order]
    ax.bar(range(len(species_order)), vals_p, bottom=bottoms,
           label=part, color=part_colors[part], width=0.6)
    bottoms += np.array(vals_p)

ax.set_xticks(range(len(species_order)))
ax.set_xticklabels(species_order, rotation=35, ha="right", fontsize=13)
ax.set_ylabel("Number of Images")
ax.set_title("Part-Type Breakdown per Species", fontweight="bold", pad=12)
ax.legend(loc="upper right", frameon=False, fontsize=13)
fig.tight_layout()
out = os.path.join(OUT_DIR, "dataset_dist_species_parts.png")
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

print("\nAll figures saved to:", OUT_DIR)
