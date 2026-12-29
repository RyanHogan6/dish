#!/usr/bin/env python3
"""Draw Figure 1: illustrated pipeline, including the DINOv3 transformation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"


def panel(ax, x, y, w, h, face):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=face,
            edgecolor="#2b2b2b",
            linewidth=0.7,
        )
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color="#333333",
        )
    )


def title(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#1a1a1a")


def caption(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=5.7, color="#333333")


def draw_photo(ax, x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, facecolor="#e4d2ae", edgecolor="#5c4a32", lw=0.6, zorder=2))
    ax.add_patch(Rectangle((x, y), s, 0.28 * s, facecolor="#b08968", edgecolor="none", zorder=3))
    ax.add_patch(Circle((x + 0.34 * s, y + 0.52 * s), 0.16 * s, facecolor="#c44536", edgecolor="#7a241c", lw=0.4, zorder=4))
    ax.add_patch(Circle((x + 0.64 * s, y + 0.48 * s), 0.13 * s, facecolor="#f3eadc", edgecolor="#8a7a62", lw=0.4, zorder=4))
    ax.add_patch(Rectangle((x + 0.60 * s, y + 0.34 * s), 0.08 * s, 0.10 * s, facecolor="#f3eadc", edgecolor="#8a7a62", lw=0.3, zorder=4))
    for i in range(1, 7):
        ax.plot([x + i * s / 7, x + i * s / 7], [y, y + s], color="white", lw=0.3, alpha=0.75, zorder=5)
        ax.plot([x, x + s], [y + i * s / 7, y + i * s / 7], color="white", lw=0.3, alpha=0.75, zorder=5)


def draw_vit(ax, x, y, w, h):
    shades = ["#d9e4f0", "#c5d5e8", "#adc4dc", "#93b2d0"]
    for i, shade in enumerate(shades):
        ax.add_patch(
            Rectangle(
                (x + i * 0.06, y + i * 0.07),
                w,
                h,
                facecolor=shade,
                edgecolor="#2f4d6a",
                lw=0.45,
                zorder=2 + i,
            )
        )
    fx, fy = x + 0.22, y + 0.28
    for r in range(4):
        for c in range(4):
            ax.add_patch(
                Rectangle(
                    (fx + c * 0.12, fy + r * 0.12),
                    0.10,
                    0.10,
                    facecolor="#f4f7fb",
                    edgecolor="#2f4d6a",
                    lw=0.25,
                    zorder=8,
                )
            )


def draw_token_map(ax, x, y, s):
    yy, xx = np.mgrid[0:14, 0:14]
    grid = (
        0.25
        + 0.55 * np.exp(-((xx - 4.2) ** 2 + (yy - 8.0) ** 2) / 16)
        + 0.35 * np.exp(-((xx - 9.5) ** 2 + (yy - 4.5) ** 2) / 12)
    )
    ax.imshow(grid, extent=(x, x + s, y, y + s), origin="lower", cmap="YlGnBu", vmin=0.15, vmax=1.0, interpolation="nearest", zorder=2)
    ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor="#234", lw=0.5, zorder=3))


def draw_pool(ax, x, y, w, h):
    colors = ["#1f4e79", "#2f6f9f", "#4f8fbf", "#7eb0d0", "#c47b4a", "#d4a06a", "#8c5a3c", "#b7845a"]
    cw, ch = w / 4, h / 2
    for r in range(2):
        for c in range(4):
            ax.add_patch(
                Rectangle(
                    (x + c * cw + 0.004, y + (1 - r) * ch + 0.004),
                    cw - 0.008,
                    ch - 0.008,
                    facecolor=colors[r * 4 + c],
                    edgecolor="white",
                    lw=0.4,
                    zorder=2,
                )
            )


def draw_vectors(ax, x, y, w, h):
    colors = ["#1f4e79", "#2f6f9f", "#4f8fbf", "#7eb0d0", "#c47b4a", "#d4a06a", "#8c5a3c", "#b7845a"]
    for i, col in enumerate(colors):
        yy = y + h - (i + 1) * (h / 8) + 0.004
        ax.add_patch(Rectangle((x, yy), w, h / 8 - 0.006, facecolor=col, edgecolor="none", zorder=2))


def draw_pulses(ax, x, y, s):
    pulses = np.array(
        [
            [0.20, 0.35, 0.55, 0.70, 0.62, 0.40, 0.28, 0.18],
            [0.30, 0.48, 0.72, 0.88, 0.80, 0.55, 0.33, 0.22],
            [0.25, 0.42, 0.66, 0.84, 0.76, 0.50, 0.30, 0.20],
            [0.18, 0.30, 0.46, 0.60, 0.52, 0.34, 0.22, 0.16],
            [0.40, 0.58, 0.74, 0.82, 0.70, 0.48, 0.32, 0.24],
            [0.52, 0.70, 0.86, 0.92, 0.78, 0.56, 0.38, 0.26],
            [0.36, 0.54, 0.70, 0.80, 0.66, 0.44, 0.28, 0.20],
            [0.22, 0.34, 0.48, 0.58, 0.46, 0.30, 0.20, 0.14],
        ]
    )
    ax.imshow(pulses, extent=(x, x + s, y, y + s), origin="upper", cmap="magma", vmin=0, vmax=1, interpolation="nearest", zorder=2)
    ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor="#234", lw=0.5, zorder=3))


def draw_dish(ax, x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, facecolor="#f6efe4", edgecolor="#6b5a45", lw=0.5, zorder=2))
    rng = np.random.default_rng(0)
    for r in range(16):
        for c in range(16):
            px = x + (c + 0.5) * s / 16
            py = y + (r + 0.5) * s / 16
            exc = rng.random() > 0.2
            ax.add_patch(
                Circle((px, py), 0.0125 * s, facecolor="#cfc6b6" if exc else "#7f97b0", edgecolor="none", zorder=3)
            )
    pads = [(1, 1), (4, 1), (6, 1), (1, 2), (1, 5), (4, 5), (6, 5), (1, 6)]
    for pc, pr in pads:
        px = x + (pc + 0.5) * s / 8
        py = y + (pr + 0.5) * s / 8
        ax.add_patch(Circle((px, py), 0.028 * s, facecolor="#e07a3d", edgecolor="#8a3e16", lw=0.35, zorder=4))


def draw_spikes(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#161616", edgecolor="#333", lw=0.5, zorder=2))
    rng = np.random.default_rng(11)
    for i in range(16):
        yy = y + (i + 0.5) * h / 16
        for s in np.where(rng.random(22) > 0.70)[0]:
            xx = x + (s + 0.5) * w / 22
            ax.plot([xx, xx], [yy - 0.008, yy + 0.008], color="#f4f4f4", lw=0.55, zorder=3)


def draw_readout(ax, x, y, w, h):
    ax.plot([x, x + w], [y, y], color="#555", lw=0.5, zorder=2)
    ax.plot([x, x], [y, y + h], color="#555", lw=0.5, zorder=2)
    t = np.linspace(0, 1, 50)
    xs = x + t * w
    truth = y + 0.12 * h + 0.70 * h * np.exp(-((t - 0.48) ** 2) / 0.028)
    pred = y + 0.14 * h + 0.64 * h * np.exp(-((t - 0.45) ** 2) / 0.032)
    ax.plot(xs, truth, color="#1f4e79", lw=1.05, zorder=3)
    ax.plot(xs, pred, color="#c47b4a", lw=1.05, ls="--", zorder=3)


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.45, 3.70))
    ax.set_xlim(0, 7.45)
    ax.set_ylim(0, 3.70)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(0, 0, 1, 1)

    ax.text(3.72, 3.52, "DINOv3 turns a photograph into eight spatial site features", ha="center", va="center", fontsize=8.2, fontweight="bold")

    tops = [
        (0.08, 2.05, 1.32, 1.28, "#f7f4ee", "1  Photograph"),
        (1.58, 2.05, 1.32, 1.28, "#eef3f8", "2  DINOv3"),
        (3.08, 2.05, 1.32, 1.28, "#eef3f8", "3  Block 7 tokens"),
        (4.58, 2.05, 1.32, 1.28, "#eef3f8", "4  Pool to 2×4"),
        (6.08, 2.05, 1.28, 1.28, "#eef6f1", "5  Site vectors"),
    ]
    for x, y, w, h, face, text in tops:
        panel(ax, x, y, w, h, face)
        title(ax, x + w / 2, y + h - 0.14, text)

    draw_photo(ax, 0.32, 2.22, 0.84)
    caption(ax, 0.74, 2.14, "224×224, patch grid")

    draw_vit(ax, 1.88, 2.22, 0.56, 0.64)
    caption(ax, 2.24, 2.14, "ViT-S/16, frozen")

    draw_token_map(ax, 3.32, 2.22, 0.84)
    caption(ax, 3.74, 2.14, "14×14 × 384-d")

    draw_pool(ax, 4.80, 2.30, 0.88, 0.66)
    caption(ax, 5.24, 2.14, "average pool")

    draw_vectors(ax, 6.30, 2.22, 0.84, 0.76)
    caption(ax, 6.72, 2.14, "8 × 384")

    for x in (1.40, 2.90, 4.40, 5.90):
        arrow(ax, x, 2.68, x + 0.18, 2.68)

    arrow(ax, 6.72, 2.05, 6.72, 1.88)
    ax.plot([6.72, 0.74], [1.88, 1.88], color="#333333", lw=0.9)
    arrow(ax, 0.74, 1.88, 0.74, 1.72)

    ax.text(3.72, 1.58, "The dish never sees the photograph, only 64 pulse strengths", ha="center", va="center", fontsize=8.2, fontweight="bold")

    bots = [
        (0.08, 0.10, 1.68, 1.32, "#eef6f1", "6  Pulse adapter"),
        (1.96, 0.10, 1.78, 1.32, "#f8f1e8", "7  Spiking dish"),
        (3.94, 0.10, 1.68, 1.32, "#f4f4f4", "8  Spike record"),
        (5.82, 0.10, 1.54, 1.32, "#f4f4f4", "9  Ridge readout"),
    ]
    for x, y, w, h, face, text in bots:
        panel(ax, x, y, w, h, face)
        title(ax, x + w / 2, y + h - 0.14, text)

    draw_pulses(ax, 0.50, 0.34, 0.84)
    caption(ax, 0.92, 0.22, "8×8 amplitudes in [0, 1]")

    draw_dish(ax, 2.42, 0.34, 0.86)
    caption(ax, 2.85, 0.22, "256 cells, noise on")

    draw_spikes(ax, 4.24, 0.36, 1.08, 0.72)
    caption(ax, 4.78, 0.22, "18 bins × 256 cells")

    draw_readout(ax, 6.04, 0.42, 1.10, 0.62)
    caption(ax, 6.59, 0.22, "held-out DINOv3, EEG")

    for x in (1.76, 3.74, 5.62):
        arrow(ax, x, 0.76, x + 0.20, 0.76)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=240)
    plt.close()
    print(OUT)


if __name__ == "__main__":
    main()
