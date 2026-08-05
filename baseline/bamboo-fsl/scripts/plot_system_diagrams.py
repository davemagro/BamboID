"""
Generate three system diagrams for thesis:
  - fig_ai_architecture.png   : AI pipeline block diagram (registration vs query)
  - fig_hardware_block.png    : Hardware component block diagram
  - fig_usage_flow.png        : Usage flowcharts (registration + identification)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(SCRIPT_DIR)
OUT_DIR    = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── colour palette ────────────────────────────────────────────────────────────
C_BACKBONE  = "#2B6CB0"
C_STORE     = "#276749"
C_HEAD      = "#C05621"
C_GATE      = "#822727"
C_IO        = "#4A5568"
C_OUTPUT_OK = "#276749"
C_OUTPUT_NO = "#822727"
C_HW_CORE   = "#2B6CB0"
C_HW_PERI   = "#553C9A"
C_HW_POWER  = "#276749"
C_HW_UI     = "#C05621"
WHITE       = "#FFFFFF"
LIGHT_GREY  = "#F7FAFC"

def box(ax, x, y, w, h, label, sublabel=None, fc="#2B6CB0", tc="white",
        fontsize=12, radius=0.03, bold=False):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad=0.01,rounding_size={radius}",
                          facecolor=fc, edgecolor="white", linewidth=1.4,
                          zorder=3)
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    if sublabel:
        ax.text(x, y + h*0.14, label, ha="center", va="center",
                fontsize=fontsize, color=tc, fontweight=weight, zorder=4)
        ax.text(x, y - h*0.22, sublabel, ha="center", va="center",
                fontsize=fontsize - 2, color=tc, alpha=0.88, zorder=4,
                style="italic")
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, color=tc, fontweight=weight, zorder=4,
                multialignment="center")

def arrow(ax, x1, y1, x2, y2, color="#4A5568", lw=1.6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=14),
                zorder=2)

def diamond(ax, x, y, w, h, label, fc="#C05621", tc="white", fontsize=12):
    dx, dy = w/2, h/2
    pts = [(x, y+dy), (x+dx, y), (x, y-dy), (x-dx, y)]
    poly = plt.Polygon(pts, closed=True, facecolor=fc, edgecolor="white",
                       linewidth=1.4, zorder=3)
    ax.add_patch(poly)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize, color=tc, zorder=4)

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — AI ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(15, 10))
fig.patch.set_facecolor(LIGHT_GREY)

titles = ["Registration Phase", "Query / Identification Phase"]
for ax, title in zip(axes, titles):
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.set_facecolor(LIGHT_GREY)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=10, color="#2D3748")

# ── LEFT: Registration ────────────────────────────────────────────────────────
ax = axes[0]
bw, bh = 0.58, 0.11

box(ax, 0.5, 0.90, bw, bh, "Reference Images",
    "Expert captures ≥1 image per species", fc=C_IO, fontsize=12)
arrow(ax, 0.5, 0.845, 0.5, 0.775)

box(ax, 0.5, 0.72, bw, bh, "DINOv3 ViT-S+/16",
    "Frozen backbone · 384-dim CLS token", fc=C_BACKBONE, fontsize=12, bold=True)
arrow(ax, 0.5, 0.675, 0.5, 0.605)

box(ax, 0.5, 0.55, bw, bh, "Embedding Store",
    "SQLite · precomputed vectors", fc=C_STORE, fontsize=12)
arrow(ax, 0.5, 0.505, 0.5, 0.435)

box(ax, 0.5, 0.38, bw, bh, "Refit Linear Probe",
    "Logistic regression on all gallery embeddings", fc=C_HEAD, fontsize=12)
arrow(ax, 0.5, 0.335, 0.5, 0.265)

box(ax, 0.5, 0.21, bw, bh, "Calibrate Rejection Threshold",
    "MSP · 5% FRR budget · cross-fit τ", fc=C_GATE, fontsize=12)
arrow(ax, 0.5, 0.165, 0.5, 0.095)

box(ax, 0.5, 0.06, bw * 0.72, bh * 0.85, "Species Registered ✓",
    fc=C_OUTPUT_OK, fontsize=12, bold=True)

# ── RIGHT: Query ──────────────────────────────────────────────────────────────
ax = axes[1]

box(ax, 0.5, 0.90, bw, bh, "Query Images",
    "Non-expert captures ≥3 images", fc=C_IO, fontsize=12)
arrow(ax, 0.5, 0.845, 0.5, 0.775)

box(ax, 0.5, 0.72, bw, bh, "DINOv3 ViT-S+/16",
    "Same frozen backbone · 384-dim CLS token", fc=C_BACKBONE, fontsize=12, bold=True)
arrow(ax, 0.5, 0.675, 0.5, 0.605)

box(ax, 0.5, 0.55, bw, bh, "Embedding Aggregation",
    "Element-wise mean of query embeddings · L2 norm", fc=C_STORE, fontsize=12)
arrow(ax, 0.5, 0.505, 0.5, 0.435)

box(ax, 0.5, 0.38, bw, bh, "Linear Probe Classifier",
    "Softmax over registered species", fc=C_HEAD, fontsize=12)
arrow(ax, 0.5, 0.335, 0.5, 0.265)

diamond(ax, 0.5, 0.21, 0.58, 0.12, "MSP > τ ?", fc=C_GATE, fontsize=12)

# Yes → Cannot Identify (right branch)
arrow(ax, 0.79, 0.21, 0.98, 0.21, color=C_OUTPUT_NO)
ax.text(0.885, 0.228, "Yes", fontsize=11, color=C_OUTPUT_NO, ha="center",
        fontweight="bold")
arrow(ax, 0.98, 0.21, 0.98, 0.117, color=C_OUTPUT_NO)
box(ax, 0.98, 0.065, 0.23, bh * 0.95, "Cannot\nIdentify",
    fc=C_OUTPUT_NO, fontsize=12)

# No → Species Identified
arrow(ax, 0.5, 0.150, 0.5, 0.102)
ax.text(0.525, 0.128, "No", fontsize=11, color=C_OUTPUT_OK, fontweight="bold")
box(ax, 0.41, 0.062, bw * 0.76, bh * 0.95,
    "Species Identified +\nKnowledgebase Info",
    fc=C_OUTPUT_OK, fontsize=12, bold=True)

fig.text(0.5, 0.01,
         "DINOv3 backbone weights are frozen and shared across both phases — "
         "the same fixed extractor processes every image at registration and query time.",
         ha="center", fontsize=11, color="#4A5568", style="italic")

fig.suptitle("AI Pipeline Architecture", fontsize=18, fontweight="bold",
             y=0.98, color="#2D3748")
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
out = os.path.join(OUT_DIR, "fig_ai_architecture.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=LIGHT_GREY)
plt.close(fig)
print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — HARDWARE BLOCK DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 9))
fig.patch.set_facecolor(LIGHT_GREY)
ax.set_xlim(0, 10); ax.set_ylim(0, 8)
ax.axis("off"); ax.set_facecolor(LIGHT_GREY)
ax.set_title("Hardware Block Diagram", fontsize=16,
             fontweight="bold", pad=10, color="#2D3748")

def hbox(x, y, w, h, label, sub=None, fc=C_HW_CORE, fs=12):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.15",
                          facecolor=fc, edgecolor="white", linewidth=1.6, zorder=3)
    ax.add_patch(rect)
    cx, cy = x + w/2, y + h/2
    if sub:
        ax.text(cx, cy + h*0.15, label, ha="center", va="center",
                fontsize=fs, color="white", fontweight="bold", zorder=4)
        ax.text(cx, cy - h*0.22, sub, ha="center", va="center",
                fontsize=fs - 2, color="white", alpha=0.88, zorder=4,
                style="italic", multialignment="center")
    else:
        ax.text(cx, cy, label, ha="center", va="center",
                fontsize=fs, color="white", fontweight="bold", zorder=4,
                multialignment="center")

def harrow(x1, y1, x2, y2, label="", color="#718096"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="<->", color=color, lw=2.0,
                                mutation_scale=11), zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + 0.20, label, ha="center", va="bottom",
                fontsize=11, color=color, fontweight="bold")

# Central: CM5
hbox(3.5, 3.1, 3.0, 2.4,
     "Raspberry Pi CM5",
     "4 GB RAM · 32 GB eMMC\nRaspberry Pi OS 64-bit",
     fc=C_HW_CORE, fs=13)

ax.text(5.0, 2.95, "WaveShare CM5-NANO-B Carrier Board",
        ha="center", va="top", fontsize=10, color="#4A5568", style="italic")

# Camera — top
hbox(3.7, 6.1, 2.6, 1.2,
     "Camera Module 3",
     "12MP Sony IMX708 · PDAF",
     fc=C_HW_PERI, fs=12)
harrow(5.0, 6.1, 5.0, 5.5, "CSI-2")

# Touchscreen — right
hbox(7.3, 3.3, 2.3, 1.8,
     "5-inch Touchscreen",
     "DSI · Touch input",
     fc=C_HW_UI, fs=12)
harrow(7.3, 4.2, 6.5, 4.2, "DSI")

# Battery — left
hbox(0.4, 3.5, 2.3, 1.4,
     "Rechargeable\nBattery",
     "5 V · USB-C",
     fc=C_HW_POWER, fs=12)
harrow(2.7, 4.2, 3.5, 4.2, "5V PWR")

# Active cooler — bottom right
hbox(5.8, 1.5, 2.2, 1.2,
     "Active Cooler",
     "Heatsink + Fan",
     fc="#553C9A", fs=12)
harrow(6.9, 2.7, 6.2, 3.1, "thermal")

# Acrylic casing — bottom
hbox(2.0, 0.4, 6.0, 1.0,
     "Acrylic Enclosure  —  Handheld Form Factor",
     fc="#4A5568", fs=12)

fig.tight_layout()
out = os.path.join(OUT_DIR, "fig_hardware_block.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=LIGHT_GREY)
plt.close(fig)
print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — USAGE FLOW DIAGRAMS
# ══════════════════════════════════════════════════════════════════════════════
fig, (ax_reg, ax_id) = plt.subplots(1, 2, figsize=(16, 15))
fig.patch.set_facecolor(LIGHT_GREY)

F_START  = "#2D3748"
F_PROC   = "#2B6CB0"
F_DEC    = "#C05621"
F_END_OK = "#276749"
F_END_NO = "#822727"
F_SYS    = "#553C9A"

# coordinate space: xlim 0-10, ylim 0-24
XL, XR, YB, YT = 0, 10, 0, 24
CX = 5.0
BW = 7.2
BH = 1.4
DW = 5.6
DH = 1.7

def fbox(ax, x, y, w, h, text, fc=F_PROC, fs=11, bold=False):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.18",
                          facecolor=fc, edgecolor="white", linewidth=1.4, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color="white", fontweight="bold" if bold else "normal",
            zorder=4, multialignment="center", linespacing=1.35)

def fdiamond(ax, x, y, w, h, text, fc=F_DEC, fs=11):
    pts = [(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)]
    poly = plt.Polygon(pts, closed=True, facecolor=fc,
                       edgecolor="white", linewidth=1.4, zorder=3)
    ax.add_patch(poly)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fs, color="white", zorder=4, multialignment="center")

def farrow(ax, x1, y1, x2, y2, lc="#4A5568"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=lc, lw=1.8,
                                mutation_scale=14), zorder=2)

def setup_ax(ax, title):
    ax.set_xlim(XL, XR); ax.set_ylim(YB, YT)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.set_facecolor(LIGHT_GREY)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=10, color="#2D3748")

# ── LEFT: Expert Registration ─────────────────────────────────────────────────
setup_ax(ax_reg, "Expert: Species Registration")

reg_steps = [
    (22.5, "Open App",                                            F_START, True),
    (20.0, "Tap ☰ Menu → Register Tab",                          F_PROC,  False),
    (17.5, "Fill in Species Details\n(name, origin, description,\nuses, propagation)", F_PROC, False),
    (15.0, "Set Min. Support Images\n(default: 5)",               F_PROC,  False),
    (12.5, "Tap + Capture Support Image\n(repeat until minimum reached)", F_PROC, False),
    (10.0, "Tap Save Species",                                    F_PROC,  False),
    (7.5,  "Embed images via DINOv3\nStore matrix in database",   F_SYS,   False),
    (5.0,  "Recalibrate Rejection\nThreshold (τ)",                F_SYS,   False),
    (2.5,  "Species Registered ✓\n→ Species List",                F_END_OK, True),
]

for i, (y, text, fc, bold) in enumerate(reg_steps):
    fbox(ax_reg, CX, y, BW, BH, text, fc=fc, fs=11, bold=bold)
    if i > 0:
        farrow(ax_reg, CX, reg_steps[i-1][0] - BH/2, CX, y + BH/2)

# ── RIGHT: Non-Expert Identification ─────────────────────────────────────────
setup_ax(ax_id, "Non-Expert: Species Identification")

id_main = [
    (22.5, "Open App → Identify Screen\n(live camera preview)", F_START, True),
    (20.0, "Tap 'Identify Species'",                            F_PROC,  False),
    (17.5, "Camera Captures Image",                             F_PROC,  False),
    (15.0, "DINOv3 Encodes Image\n(embedding cached per capture)", F_SYS, False),
    (12.5, "Aggregate Embeddings + LP Classify\n(live result shown after ≥ 3 images)", F_SYS, False),
]

for i, (y, text, fc, bold) in enumerate(id_main):
    fbox(ax_id, CX, y, BW, BH, text, fc=fc, fs=11, bold=bold)
    if i > 0:
        farrow(ax_id, CX, id_main[i-1][0] - BH/2, CX, y + BH/2)

# Decision 1: Add more photos?
D1Y = 10.0
farrow(ax_id, CX, 12.5 - BH/2, CX, D1Y + DH/2)
fdiamond(ax_id, CX, D1Y, DW, DH, "Add more photos?", fc=F_DEC, fs=11)

# YES → loop-back to "Tap Identify Species" (y=20.0)
LOOP_X = 8.8
ax_id.plot([CX + DW/2, LOOP_X], [D1Y, D1Y], color=F_PROC, lw=1.8, zorder=2)
ax_id.plot([LOOP_X, LOOP_X],    [D1Y, 20.0], color=F_PROC, lw=1.8, zorder=2)
farrow(ax_id, LOOP_X, 20.0, CX + BW/2, 20.0, lc=F_PROC)
ax_id.text(LOOP_X + 0.14, (D1Y + 20.0) / 2, "Yes\n(+Add\nPhoto)",
           ha="left", va="center", fontsize=10, color=F_PROC,
           multialignment="center", clip_on=False)

# NO → "Tap View Results"
VR_Y = 7.5
farrow(ax_id, CX, D1Y - DH/2, CX, VR_Y + BH/2)
ax_id.text(CX + 0.3, (D1Y - DH/2 + VR_Y + BH/2) / 2, "No",
           ha="left", va="center", fontsize=11, color="#4A5568", fontweight="bold")
fbox(ax_id, CX, VR_Y, BW, BH, "Tap ✓ View Results", fc=F_PROC, fs=11)

# Decision 2: Rejection gate?
D2Y = 5.0
farrow(ax_id, CX, VR_Y - BH/2, CX, D2Y + DH/2)
fdiamond(ax_id, CX, D2Y, DW, DH, "Rejection gate fired?", fc=F_DEC, fs=11)

L_X = CX - DW/2   # = 2.2
R_X = CX + DW/2   # = 7.8
BR_Y = 2.0
BR_W = 4.0
BR_H = BH * 1.5

# NO → Species Identified
ax_id.plot([L_X, L_X], [D2Y, BR_Y + BR_H/2], color=F_END_OK, lw=1.8, zorder=2)
ax_id.annotate("", xy=(L_X, BR_Y + BR_H/2), xytext=(L_X, D2Y - 0.01),
               arrowprops=dict(arrowstyle="-|>", color=F_END_OK, lw=1.8,
                               mutation_scale=14), zorder=2)
ax_id.text(L_X - 0.25, D2Y + 0.6, "No", ha="right", va="center",
           fontsize=11, color=F_END_OK, fontweight="bold")
fbox(ax_id, L_X, BR_Y, BR_W, BR_H, "Result Screen:\nSpecies + Profile",
     fc=F_END_OK, fs=11, bold=True)

# YES → Cannot Identify
ax_id.plot([R_X, R_X], [D2Y, BR_Y + BR_H/2], color=F_END_NO, lw=1.8, zorder=2)
ax_id.annotate("", xy=(R_X, BR_Y + BR_H/2), xytext=(R_X, D2Y - 0.01),
               arrowprops=dict(arrowstyle="-|>", color=F_END_NO, lw=1.8,
                               mutation_scale=14), zorder=2)
ax_id.text(R_X + 0.25, D2Y + 0.6, "Yes", ha="left", va="center",
           fontsize=11, color=F_END_NO, fontweight="bold")
fbox(ax_id, R_X, BR_Y, BR_W, BR_H, "Result Screen:\nCannot Identify",
     fc=F_END_NO, fs=11, bold=True)

fig.suptitle("System Usage Flows", fontsize=18,
             fontweight="bold", y=0.995, color="#2D3748")
fig.tight_layout(rect=[0, 0, 1, 0.98])
out = os.path.join(OUT_DIR, "fig_usage_flow.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=LIGHT_GREY)
plt.close(fig)
print(f"Saved: {out}")

print("\nAll system diagrams saved to:", OUT_DIR)
