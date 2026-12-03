"""Draw the result charts shown in the README from the two result files.

    python plot_results.py

Writes ``docs/results_summary.png`` (overall metrics) and ``docs/results_per_class.png``
(box F1 per class), each comparing the main ``test_new`` set with the development ``test`` set.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("test_new", "test_new (main)", "#257de0"), ("test", "test (development)", "#f47230")]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 200
PX = DPI / 100            # the charts are laid out for display at 100 px per inch
BAR, GAP, RADIUS = 10 * PX, 2 * PX, 4 * PX
SUMMARY = [("overall_accuracy", "Class accuracy"),
           ("overall_fully_correct", "Fully correct images"),
           ("overall_box_recall_iou50", "Box recall @ IoU 0.5"),
           ("overall_box_precision_iou50", "Box precision @ IoU 0.5"),
           ("overall_box_f1_iou50", "Box F1 @ IoU 0.5")]


def load(name):
    with open(os.path.join(HERE, "output", f"{name}_results.json"), encoding="utf-8") as fh:
        return json.load(fh)["summary"]


def bar(ax, x0, x1, y_mid, colour):
    """Horizontal bar in display pixels: square at the baseline, rounded at the data end."""
    r = min(RADIUS, max(x1 - x0, 0.1))
    top, bottom = y_mid + BAR / 2, y_mid - BAR / 2
    verts = [(x0, bottom), (x1 - r, bottom), (x1, bottom), (x1, bottom + r), (x1, top - r),
             (x1, top), (x1 - r, top), (x0, top), (x0, bottom)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=colour, edgecolor="none",
                           transform=IdentityTransform(), clip_on=False, zorder=3))


def chart(path, title, subtitle, rows, values):
    """rows: list of labels; values: {set name: [value per row]} in percent."""
    height = 1.25 + 0.36 * len(rows)
    fig = plt.figure(figsize=(9, height), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.30, 0.42 / height, 0.62, 1 - 1.30 / height])
    ax.set_xlim(0, 100)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)], fontsize=8, color=INK_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=9, color=INK)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.6)

    fig.canvas.draw()
    for i in range(len(rows)):
        for k, (name, _, colour) in enumerate(SETS):
            v = values[name][i]
            x0, y = ax.transData.transform((0, i))
            x1, _ = ax.transData.transform((v, i))
            y_mid = y + (0.5 - k) * (BAR + GAP)
            bar(ax, x0, x1, y_mid, colour)
            ax.annotate(f"{v:.1f}%", xy=(x1, y_mid), xycoords="figure pixels", xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7.5, color=INK)

    fig.text(0.03, 1 - 0.30 / height, title, fontsize=12, fontweight="bold", color=INK, va="center")
    fig.text(0.03, 1 - 0.56 / height, subtitle, fontsize=8.5, color=INK_2, va="center")
    x = 0.30
    for _, label, colour in SETS:
        fig.patches.append(plt.Rectangle((x, 1 - 0.86 / height), 0.012, 0.10 / height, color=colour,
                                         transform=fig.transFigure, figure=fig))
        fig.text(x + 0.018, 1 - 0.81 / height, label, fontsize=8.5, color=INK, va="center")
        x += 0.22
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


def main():
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    data = {name: load(name) for name, _, _ in SETS}
    n = {name: data[name]["original_metrics_reproduced"]["images"] for name in data}

    chart(os.path.join(HERE, "docs", "results_summary.png"),
          "Overall results",
          f"Share of images or boxes, {n['test_new']} images per test set",
          [label for _, label in SUMMARY],
          {name: [data[name]["original_metrics_reproduced"][key] for key, _ in SUMMARY] for name in data})

    per_class = data["test_new"]["per_class"]
    classes = sorted(per_class, key=lambda c: -per_class[c]["box_f1_iou50"])
    chart(os.path.join(HERE, "docs", "results_per_class.png"),
          "Box F1 @ IoU 0.5 per class",
          "Sorted by test_new; number of test_new images in brackets",
          [f"{c} ({per_class[c]['images']})" for c in classes],
          {name: [data[name]["per_class"][c]["box_f1_iou50"] for c in classes] for name in data})


if __name__ == "__main__":
    main()
