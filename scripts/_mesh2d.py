"""Mesh drawing functions."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", "/tmp/reduced_cfk_mesh_figures_mpl")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import matplotlib.patheffects as effects
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
SOURCE = HERE / "data"
METHODS = {"grande": "Grande red-green", "reduced": "Reduced CFK"}
DATASETS = {"hyperplane": ("line", "a line"),
            "sphere": ("sphere", "a circle"),
            "hypercube": ("cube", "a square")}
STAGES = ("Initial mesh", "First refinement", "Second refinement", "Third refinement",
          "Fourth refinement", "Fifth refinement", "Sixth refinement", "Seventh refinement",
          "Eighth refinement", "Ninth refinement", "Tenth refinement")



from _common import digest

def quality(points, facets):
    triangles = points[facets]
    u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    twice_area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    squares = sum(np.sum((triangles[:, i] - triangles[:, j]) ** 2, axis=1)
                  for i, j in ((0, 1), (0, 2), (1, 2)))
    assert np.all(twice_area > 0) and np.isclose(twice_area.sum() / 2, 1, atol=1e-13)
    return 2 * np.sqrt(3) * twice_area / squares


def fatness_label(value):
    # Preserve small positive minima instead of rounding them to zero.
    return f"{value:.3f}" if value >= .01 else f"{value:.3g}"


def curve_points(surface):
    center = np.asarray(surface["center"])
    if surface["kind"] == "sphere":
        angles = np.linspace(0, 2 * np.pi, 2049)
        return center + surface["size"] * np.column_stack((np.cos(angles), np.sin(angles)))
    if surface["kind"] == "cube":
        corners = surface["size"] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
        return center + corners @ np.asarray(surface["rotation"]).T
    a, b = surface["normal"]
    offset = surface["offset"]
    intersections = []
    for x in (0., 1.):
        if b and 0 <= (y := (offset - a * x) / b) <= 1:
            intersections.append((x, y))
    for y in (0., 1.):
        if a and 0 <= (x := (offset - b * y) / a) <= 1:
            intersections.append((x, y))
    intersections = np.unique(intersections, axis=0)
    assert intersections.shape == (2, 2)
    return intersections


def level_set(points, surface):
    if surface["kind"] == "sphere":
        return np.sum((points - surface["center"]) ** 2, axis=-1) - surface["size"] ** 2
    if surface["kind"] == "cube":
        return np.max(np.abs((points - surface["center"]) @ surface["rotation"]), axis=-1) - surface["size"]
    return points @ surface["normal"] - surface["offset"]


def draw_panel(ax, row, curve, desktop):
    width = .30 if desktop and row["level"] >= 4 else .55
    polygons = PolyCollection(row["points"][row["facets"]], array=row["quality"],
                              cmap="plasma", norm=Normalize(0, 1), edgecolors="#25252b",
                              linewidths=width, antialiaseds=True)
    ax.add_collection(polygons)
    curve_width = 1.8 if desktop else 3.
    line, = ax.plot(curve[:, 0], curve[:, 1], color="#00b8cd", linewidth=curve_width, zorder=5)
    line.set_path_effects([effects.Stroke(linewidth=curve_width + 1.4, foreground="#12313a"), effects.Normal()])
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
    title = ax.annotate(STAGES[row["level"]], xy=(.5, 1), xycoords="axes fraction",
                        xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=21)
    labels = (f"Number of triangles: {row['triangles']}",
              f"Mean RMS fatness: {fatness_label(row['mean'])}",
              f"Minimum RMS fatness: {fatness_label(row['minimum'])}")
    texts = [title]
    for offset, label in zip((-22, -46, -70), labels):
        texts.append(ax.annotate(label, xy=(.5, 0), xycoords="axes fraction",
                                 xytext=(0, offset), textcoords="offset points",
                                 ha="center", va="top", fontsize=17))
    return polygons, texts


def plot_sequence(experiment, output):
    desktop = False
    slug, shape = DATASETS[experiment["dataset"]]
    rows = experiment["rows"] if desktop else experiment["rows"][:4]
    nrows = 3 if desktop else 1
    fig = plt.figure(figsize=(18.4, 18.3 if desktop else 6.3), facecolor="white")
    grid = fig.add_gridspec(nrows, 5, width_ratios=[1, 1, 1, 1, .052],
                           left=.045, right=.952, bottom=.09 if desktop else .28,
                           top=.91 if desktop else .82, wspace=.20, hspace=.70)
    axes, texts = [], []
    for i, row in enumerate(rows):
        ax = fig.add_subplot(grid[i // 4, i % 4])
        polygons, panel_texts = draw_panel(ax, row, experiment["curve"], desktop)
        axes.append(ax)
        texts.extend(panel_texts)
    bar = fig.colorbar(polygons, cax=fig.add_subplot(grid[:, 4]), ticks=np.linspace(0, 1, 6))
    bar.set_label("RMS fatness", fontsize=16, labelpad=11)
    bar.ax.tick_params(labelsize=14)
    bar.outline.set_linewidth(.6)
    title = f"Adaptive refinement near {shape} in 2D — {METHODS[experiment['method']]}"
    overall = fig.suptitle(title, fontsize=26, x=.5, y=.985 if desktop else .973)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in [overall, *texts]]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), title
    assert not any(box.overlaps(ax.get_window_extent(renderer)) for box in boxes for ax in axes), title
    version = "desktop" if desktop else "paper"
    filename = f"d2_{slug}_{experiment['method']}.pdf"
    path = output / "meshes" / filename
    fig.savefig(path, bbox_inches="tight", pad_inches=.04,
                metadata={"Title": title, "Subject": f"Saved paper experiments, levels 0–{len(rows)-1}; RMS fatness on [0,1]",
                          "Creator": "reduced-cfk: generate_2d_figures.py"})
    plt.close(fig)
    pdf_text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
    assert METHODS[experiment["method"]] in pdf_text
    assert pdf_text.count("Number of triangles:") == len(rows)
    for row in rows:
        assert STAGES[row["level"]] in pdf_text
        assert f"Number of triangles: {row['triangles']}" in pdf_text
        assert f"Mean RMS fatness: {fatness_label(row['mean'])}" in pdf_text
        assert f"Minimum RMS fatness: {fatness_label(row['minimum'])}" in pdf_text
    preview = output / "previews" / path.stem
    subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "2600", "-png", str(path), str(preview)], check=True)
    return {"file": str(path.relative_to(output)), "sha256": digest(path),
            "dataset": experiment["dataset"], "method": experiment["method"],
            "levels": [row["level"] for row in rows], "panel_count": len(rows),
            "text_and_layout_checked": True}

