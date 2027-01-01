#!/usr/bin/env python3
"""Draw later-round figures from verified 10-subject scores."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 8.5,
        "axes.linewidth": 0.6,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

NAVY = "#1f4e79"
STEEL = "#5b8db8"
GRAY = "#b0b0b0"
SLATE = "#6e6e6e"


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def packaging_2x2():
    # Source: round3a-2x2-results.md, 10-subject mean, k=64, 5x3 seed grid.
    labels = ["ViT\nsite", "ViT\nPCA", "ConvNeXt\nsite", "ConvNeXt\nPCA"]
    on_r = [0.2925, 0.2552, 0.2391, 0.1991]
    kept = [63.6, 50.4, 67.8, 45.6]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55))

    ax = axes[0]
    colors = [NAVY, STEEL, NAVY, STEEL]
    bars = ax.bar(x, on_r, color=colors, width=0.72)
    for bar, val in zip(bars, on_r):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.4f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("After-dish EEG r")
    ax.set_ylim(0, 0.38)
    _style(ax)

    ax = axes[1]
    bars = ax.bar(x, kept, color=colors, width=0.72)
    for bar, val in zip(bars, kept):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.1, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Kept fraction")
    ax.set_ylim(0, 86)
    _style(ax)

    fig.tight_layout()
    fig.savefig(OUT / "packaging-2x2.png")
    plt.close(fig)


def round4_packaging():
    # Source: round4-packaging-results.md, 10-subject mean, 3x1 seed grid.
    labels = [
        "ViT site\n8×8",
        "ViT PCA\n8×8",
        "ViT spectrum\n+ xpad 8×8",
        "ViT spectrum\n+ xpad 8×16",
        "ViT site\n+ xpad 8×16",
        "ViT stagger\n+ xpad 8×8",
    ]
    on_r = [0.2945, 0.2560, 0.3100, 0.3122, 0.3030, 0.2212]
    fig, ax = plt.subplots(figsize=(7.15, 2.65))
    x = np.arange(len(labels))
    colors = [STEEL, GRAY, NAVY, NAVY, STEEL, SLATE]
    bars = ax.bar(x, on_r, color=colors, width=0.72)
    for bar, val in zip(bars, on_r):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.4f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("After-dish EEG r")
    ax.set_ylim(0, 0.40)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "round4-packaging.png")
    plt.close(fig)


if __name__ == "__main__":
    packaging_2x2()
    round4_packaging()
