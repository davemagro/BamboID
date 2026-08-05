"""BamboID pictorial wiring diagram (Fritzing-style, first-pass sample)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, PathPatch, Wedge, Polygon
from matplotlib.path import Path

fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 200)
ax.set_ylim(0, 145)
ax.set_aspect("equal")
ax.axis("off")

# ---------- palette ----------
PCB      = "#1F7A46"; PCB_E = "#155C34"
GOLD     = "#E3B341"
DARK     = "#20272E"; DARK_E = "#0E1216"
SILVER   = "#CBD3DB"; SILVER_E = "#9AA5B1"
TAN      = "#E8D9A8"; TAN_E = "#C7B36A"
SCREEN   = "#141B22"
BLUE     = "#2F6FE0"; BLUE_E = "#1E4FA8"
WIRE_R   = "#D64545"; WIRE_K = "#3A3F44"; CABLE = "#7A8794"
LABEL    = "#1A2229"; SUB = "#59636D"
SHADOW   = "#000000"

def shadow(x, y, w, h, rad=1.5):
    ax.add_patch(FancyBboxPatch((x-w/2+1.2, y-h/2-1.6), w, h,
        boxstyle=f"round,pad=0.1,rounding_size={rad}",
        fc=SHADOW, ec="none", alpha=0.10, zorder=1))

def rrect(x, y, w, h, fc, ec, lw=1.4, rad=1.2, z=3, alpha=1):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
        boxstyle=f"round,pad=0.05,rounding_size={rad}",
        fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))

def label(x, y, name, sub=None):
    ax.text(x, y, name, ha="center", va="top", fontsize=11,
            fontweight="bold", color=LABEL, zorder=8)
    if sub:
        ax.text(x, y-4.4, sub, ha="center", va="top", fontsize=9,
                color=SUB, zorder=8)

def cable(p0, p1, color, lw=3.4, rad=0.5, z=2):
    (x0, y0), (x1, y1) = p0, p1
    mx, my = (x0+x1)/2, (y0+y1)/2
    # control points bulge perpendicular for an organic cable
    dx, dy = x1-x0, y1-y0
    cx, cy = mx - dy*rad*0.18, my + dx*rad*0.18
    pth = Path([(x0, y0), (cx, cy), (x1, y1)],
               [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    ax.add_patch(PathPatch(pth, fc="none", ec=color, lw=lw,
                 capstyle="round", zorder=z))

def ribbon(p0, p1, z=2):
    """flat tan FPC ribbon = thick tan cable with thin stripe lines."""
    cable(p0, p1, TAN_E, lw=8.5, z=z)
    cable(p0, p1, TAN,   lw=6.5, z=z)

def wtag(x, y, text, color=LABEL):
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5,
            fontweight="bold", color=color, zorder=9,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

# =================== components ===================

def carrier(cx, cy):
    w, h = 62, 34
    shadow(cx, cy, w, h, 2)
    rrect(cx, cy, w, h, PCB, PCB_E, lw=1.6, rad=2)
    # mounting holes
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Circle((cx+sx*(w/2-3.2), cy+sy*(h/2-3.2)), 1.4,
                         fc=GOLD, ec="#9C7A1E", lw=0.8, zorder=4))
    # CM5 module (dark board + silver lid) sitting on carrier
    rrect(cx, cy+6, 30, 15, DARK, DARK_E, rad=1, z=5)
    rrect(cx, cy+6, 22, 9, SILVER, SILVER_E, rad=0.8, z=6)
    ax.text(cx, cy+6, "CM5", ha="center", va="center", fontsize=8.5,
            color="#2A2F35", fontweight="bold", zorder=7)
    # GPIO header (row of pins) along bottom
    rrect(cx, cy-11, 34, 3.2, DARK, DARK_E, rad=0.4, z=5)
    for i in range(18):
        ax.add_patch(Circle((cx-16.2+i*1.9, cy-11), 0.5, fc=GOLD, ec="none", zorder=6))
    # USB-C port on bottom edge
    rrect(cx-8, cy-h/2+0.4, 7, 2.6, SILVER, SILVER_E, rad=0.8, z=6)
    # CSI / DSI FPC connectors (tan) on the left edge
    rrect(cx-w/2+2.0, cy+7, 3.0, 9, TAN, TAN_E, rad=0.4, z=6)
    rrect(cx-w/2+2.0, cy-5, 3.0, 9, TAN, TAN_E, rad=0.4, z=6)
    # fan header on right edge
    rrect(cx+w/2-2.0, cy+8, 3.0, 5, DARK, DARK_E, rad=0.3, z=6)
    return dict(csi=(cx-w/2+2, cy+7), dsi=(cx-w/2+2, cy-5),
                fan=(cx+w/2-2, cy+8), usbc=(cx-8, cy-h/2+0.4),
                top=(cx, cy+h/2), bot=(cx, cy-h/2))

def camera(cx, cy):
    s = 22
    shadow(cx, cy, s, s, 1.5)
    rrect(cx, cy, s, s, PCB, PCB_E, rad=1.5)
    ax.add_patch(Circle((cx, cy+1), 6.4, fc=DARK, ec=DARK_E, lw=1.2, zorder=5))
    ax.add_patch(Circle((cx, cy+1), 4.0, fc="#0B0E11", ec="#3A4249", lw=1, zorder=6))
    ax.add_patch(Circle((cx-1.4, cy+2.4), 1.1, fc="#5B6B78", ec="none", zorder=7))  # glint
    for sx in (-1, 1):
        ax.add_patch(Circle((cx+sx*(s/2-2.4), cy-s/2+2.4), 1.0, fc=GOLD, ec="none", zorder=6))
    return dict(port=(cx, cy-s/2))

def touchscreen(cx, cy):
    w, h = 32, 40
    shadow(cx, cy, w, h, 2)
    rrect(cx, cy, w, h, DARK, DARK_E, rad=2)
    rrect(cx, cy+1, w-7, h-9, SCREEN, "#2A3947", lw=1, rad=1)
    # subtle screen reflection
    ax.add_patch(Polygon([(cx-w/2+5, cy+h/2-6), (cx-w/2+13, cy+h/2-6),
                          (cx-w/2+6, cy-h/2+7), (cx-w/2+2, cy-h/2+7)],
                 closed=True, fc="#20303E", ec="none", alpha=0.6, zorder=5))
    return dict(port=(cx+w/2, cy))

def cooler(cx, cy):
    w, h = 30, 22
    shadow(cx, cy, w, h, 1.2)
    rrect(cx, cy-3, w, h-6, SILVER, SILVER_E, rad=1)  # heatsink base
    for i in range(9):  # fins
        ax.add_patch(Rectangle((cx-w/2+2.4+i*3.0, cy-h/2+1.5), 1.4, h-9,
                     fc="#B4BEC8", ec="#93A0AB", lw=0.5, zorder=4))
    # fan on top
    ax.add_patch(Circle((cx, cy+7), 7.2, fc=DARK, ec=DARK_E, lw=1.2, zorder=5))
    for a in range(0, 360, 60):
        ax.add_patch(Wedge((cx, cy+7), 6.4, a, a+34, fc="#39424B", ec="none", zorder=6))
    ax.add_patch(Circle((cx, cy+7), 2.0, fc="#5B6B78", ec="none", zorder=7))
    return dict(port=(cx-w/2, cy-2))

def powerboard(cx, cy):
    w, h = 46, 18
    shadow(cx, cy, w, h, 1.2)
    rrect(cx, cy, w, h, "#264A73", "#173352", rad=1.2)  # dark blue board
    # micro-USB (right) + USB-C (top)
    rrect(cx+w/2-0.4, cy+2, 2.6, 4.5, SILVER, SILVER_E, rad=0.6, z=6)   # micro-usb (right edge)
    rrect(cx-6, cy+h/2-0.4, 7, 2.6, SILVER, SILVER_E, rad=0.8, z=6)      # usb-c (top edge)
    # a couple of chips
    rrect(cx+4, cy-1, 8, 5, DARK, DARK_E, rad=0.4, z=5)
    rrect(cx-12, cy-1, 5, 4, DARK, DARK_E, rad=0.4, z=5)
    return dict(usbc=(cx-6, cy+h/2), microusb=(cx+w/2, cy+2),
                batt=(cx-w/2, cy))

def battery(cx, cy):
    w, h = 40, 22
    shadow(cx, cy, w, h, 3)
    rrect(cx, cy, w, h, BLUE, BLUE_E, rad=3)
    ax.text(cx, cy, "5V", ha="center", va="center", fontsize=12,
            fontweight="bold", color="white", zorder=6)
    # leads out the right side
    return dict(leads=(cx+w/2, cy))

def plug(cx, cy):
    # simple USB plug icon
    rrect(cx, cy, 12, 8, DARK, DARK_E, rad=1)
    rrect(cx-3, cy, 4, 4, SILVER, SILVER_E, rad=0.4, z=5)
    return dict(tip=(cx-6, cy))

# =================== layout ===================
C  = carrier(100, 86)
CA = camera(34, 122)
TS = touchscreen(30, 68)
CO = cooler(170, 112)
PB = powerboard(100, 24)
BT = battery(26, 20)
PL = plug(178, 24)

# ---- ribbons (data) ----
ribbon(CA["port"], C["csi"])
ribbon(TS["port"], C["dsi"])
wtag(56, 108, "CSI", DARK); wtag(58, 74, "DSI / MIPI", DARK)

# ---- fan wires (power) ----
cable(CO["port"], C["fan"], WIRE_R, lw=2.2)
cable((CO["port"][0], CO["port"][1]-2.5), (C["fan"][0], C["fan"][1]-2.5), WIRE_K, lw=2.2)
wtag(150, 100, "fan header", WIRE_K)

# ---- power cabling ----
cable(PB["usbc"], C["bot"], CABLE, lw=4.2); wtag(112, 52, "USB-C 5V", LABEL)
cable(BT["leads"], PB["batt"], WIRE_R, lw=2.4)
cable((BT["leads"][0], BT["leads"][1]-3), (PB["batt"][0], PB["batt"][1]-3), WIRE_K, lw=2.4)
wtag(62, 24, "battery leads", WIRE_K)
cable(PL["tip"], PB["microusb"], CABLE, lw=3.4); wtag(152, 26, "micro-USB", LABEL)

# ---- name labels ----
ax.text(100, 108, "WaveShare CM5-NANO-B", ha="center", va="bottom",
        fontsize=11.5, fontweight="bold", color=LABEL, zorder=8)
ax.text(100, 107.5, "carrier board + Compute Module 5", ha="center", va="top",
        fontsize=9, color=SUB, zorder=8)
label(34, 122-14, "Camera Module 3")
label(30, 68-23, "5-inch Touchscreen")
label(170, 112-15, "Active Cooler")
label(100, 24-11, "Power-Management Board")
label(26, 20-13, "Rechargeable Battery")
label(178, 24-6, "Charger", None)

plt.tight_layout()
out = r"assets/prototype/circuit_diagram.png"
plt.savefig(out, dpi=190, bbox_inches="tight", facecolor="white")
print("saved", out)
