"""Visualization for Experiment 5: Camera Robustness (photometric augmentation profiles)."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RESULTS_PATH = "results/eval_lolo_dinov3_vits_lp_k10_q5_camera/lolo_results.json"
OUT_DIR = "results/figures/camera_robustness"

PROFILE_LABELS = {
    "clean": "Clean",
    "warm_white_balance": "Warm WB",
    "cool_white_balance": "Cool WB",
    "low_light": "Low Light",
    "overexposed": "Overexposed",
    "noisy_sensor": "Noisy Sensor",
    "soft_lens": "Soft Lens",
    "desaturated": "Desaturated",
    "low_dynamic_range": "Low DR",
    "low_quality": "Low Quality",
}

# Profiles sorted by deviation from clean (best → worst), clean first
PROFILE_ORDER = [
    "clean",
    "overexposed",
    "warm_white_balance",
    "low_dynamic_range",
    "cool_white_balance",
    "soft_lens",
    "desaturated",
    "low_quality",
    "noisy_sensor",
    "low_light",
]

SPECIES_ORDER = [
    "bangto", "bolo", "botong", "budha",
    "chinese-bamboo", "green-tiring", "tinik",
    "unknown-species-1", "yellow-tiring",
]

SPECIES_LABELS = {
    "bangto": "Bangto",
    "bolo": "Bolo",
    "botong": "Botong",
    "budha": "Budha",
    "chinese-bamboo": "Chinese Bamboo",
    "green-tiring": "Green Tiring",
    "tinik": "Tinik",
    "unknown-species-1": "Unknown-1",
    "yellow-tiring": "Yellow Tiring",
}


def load():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def plot_profile_bar(data, out_dir):
    """Bar chart: mean accuracy per profile with std error bars. Clean highlighted."""
    sbp = data["summaries_by_profile"]
    profiles = PROFILE_ORDER
    means = [sbp[p]["mean_accuracy"] * 100 for p in profiles]
    stds = [sbp[p]["std_accuracy"] * 100 for p in profiles]
    labels = [PROFILE_LABELS[p] for p in profiles]

    clean_mean = sbp["clean"]["mean_accuracy"] * 100

    colors = []
    for p, m in zip(profiles, means):
        if p == "clean":
            colors.append("#2196F3")  # blue for clean baseline
        elif m >= clean_mean - 1.2:
            colors.append("#4CAF50")  # green: within ±1.2pp
        elif m >= clean_mean - 5.0:
            colors.append("#FF9800")  # orange: moderate drop
        else:
            colors.append("#F44336")  # red: large drop

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(profiles))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88,
                  error_kw={"elinewidth": 1.2, "ecolor": "#444"})

    # Reference line at clean
    ax.axhline(clean_mean, color="#2196F3", linewidth=1.2, linestyle="--", alpha=0.7, label=f"Clean baseline ({clean_mean:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Mean LOLO Accuracy (%)", fontsize=11)
    ax.set_title("Experiment 5: Camera Robustness — Per-Profile Accuracy", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Legend patches for color coding
    patch_safe = mpatches.Patch(color="#4CAF50", alpha=0.88, label="Within ±1.2 pp of clean")
    patch_mod = mpatches.Patch(color="#FF9800", alpha=0.88, label="−1.2 to −5.0 pp")
    patch_large = mpatches.Patch(color="#F44336", alpha=0.88, label="> −5.0 pp drop")
    patch_clean = mpatches.Patch(color="#2196F3", alpha=0.88, label="Clean baseline")
    ax.legend(handles=[patch_clean, patch_safe, patch_mod, patch_large], fontsize=8.5, loc="lower right")

    fig.tight_layout()
    path = os.path.join(out_dir, "camera_robustness_profile_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_species_heatmap(data, out_dir):
    """Heatmap: species × profile accuracy matrix (drop vs clean shown)."""
    sbp = data["summaries_by_profile"]
    profiles = PROFILE_ORDER
    species = SPECIES_ORDER

    # Build matrix of absolute accuracies
    matrix = np.zeros((len(species), len(profiles)))
    for j, prof in enumerate(profiles):
        psa = sbp[prof]["per_species_accuracy"]
        for i, sp in enumerate(species):
            v = psa.get(sp)
            matrix[i, j] = (v * 100) if v is not None else np.nan

    # Delta matrix (vs clean)
    clean_col = matrix[:, 0].copy()
    delta = matrix - clean_col[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1]})

    # Left: absolute accuracy
    ax = axes[0]
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(profiles)))
    ax.set_xticklabels([PROFILE_LABELS[p] for p in profiles], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(species)))
    ax.set_yticklabels([SPECIES_LABELS[s] for s in species], fontsize=9)
    ax.set_title("Accuracy per Species × Profile (%)", fontsize=11, fontweight="bold")
    for i in range(len(species)):
        for j in range(len(profiles)):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=7.5, color="black" if 20 < v < 80 else "white")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Accuracy (%)")

    # Right: delta vs clean
    ax2 = axes[1]
    # Mask clean column (all zeros)
    delta_display = delta.copy()
    delta_display[:, 0] = np.nan
    im2 = ax2.imshow(delta_display, cmap="RdYlGn", vmin=-20, vmax=20, aspect="auto")
    ax2.set_xticks(range(len(profiles)))
    ax2.set_xticklabels([PROFILE_LABELS[p] for p in profiles], rotation=35, ha="right", fontsize=9)
    ax2.set_yticks(range(len(species)))
    ax2.set_yticklabels([SPECIES_LABELS[s] for s in species], fontsize=9)
    ax2.set_title("Δ vs. Clean (pp)", fontsize=11, fontweight="bold")
    for i in range(len(species)):
        for j in range(len(profiles)):
            v = delta_display[i, j]
            if not np.isnan(v):
                sign = "+" if v >= 0 else ""
                ax2.text(j, i, f"{sign}{v:.0f}", ha="center", va="center",
                         fontsize=7.5, color="black" if -15 < v < 15 else "white")
    plt.colorbar(im2, ax=ax2, fraction=0.03, pad=0.02, label="Δ Accuracy (pp)")

    fig.suptitle("Experiment 5: Camera Robustness — Species × Profile Breakdown", fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "camera_robustness_species_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_deviation_from_clean(data, out_dir):
    """Compact single figure: profile deviation from clean, sorted, with annotation."""
    sbp = data["summaries_by_profile"]
    clean_mean = sbp["clean"]["mean_accuracy"] * 100

    # All augmentation profiles (no clean)
    aug_profiles = [p for p in PROFILE_ORDER if p != "clean"]
    means = [sbp[p]["mean_accuracy"] * 100 for p in aug_profiles]
    deltas = [m - clean_mean for m in means]
    labels = [PROFILE_LABELS[p] for p in aug_profiles]

    # Sort by delta descending (best first)
    sorted_idx = sorted(range(len(deltas)), key=lambda i: deltas[i], reverse=True)
    deltas_s = [deltas[i] for i in sorted_idx]
    labels_s = [labels[i] for i in sorted_idx]
    means_s = [means[i] for i in sorted_idx]

    colors = ["#4CAF50" if d >= -1.2 else ("#FF9800" if d >= -5.0 else "#F44336") for d in deltas_s]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(aug_profiles))
    bars = ax.barh(y, deltas_s, color=colors, alpha=0.88)

    ax.axvline(0, color="#2196F3", linewidth=1.5, linestyle="--", alpha=0.8)
    ax.axvline(-1.2, color="#aaa", linewidth=1.0, linestyle=":", alpha=0.6)

    for i, (bar, acc) in enumerate(zip(bars, means_s)):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{acc:.1f}%", va="center", ha="left", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels_s, fontsize=10)
    ax.set_xlabel("Δ vs. Clean (percentage points)", fontsize=10)
    ax.set_title("Experiment 5: Profile Deviation from Clean Baseline", fontsize=11, fontweight="bold")
    ax.set_xlim(min(deltas_s) - 3, max(deltas_s) + 4)
    ax.annotate(f"Clean baseline: {clean_mean:.1f}%", xy=(0.01, 0.97),
                xycoords="axes fraction", fontsize=8.5, color="#2196F3",
                va="top", ha="left")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "camera_robustness_deviation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load()
    plot_profile_bar(data, OUT_DIR)
    plot_deviation_from_clean(data, OUT_DIR)
    plot_species_heatmap(data, OUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
