"""Geometric intersection and rendering for the 3D paper illustrations."""
from __future__ import annotations

import csv
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from _mesh2d import METHODS, STAGES, fatness_label, level_set, plt, np, Normalize
from _common import digest
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

DATASETS = {"hyperplane": ("plane", "a plane"),
            "sphere": ("sphere", "a sphere"),
            "hypercube": ("cube", "a cube")}
FACES = np.array(list(combinations(range(4), 3)))
EDGES = np.array(list(combinations(range(4), 2)))
ELEVATION, AZIMUTH = 25., 35.
GEOMETRY_TOLERANCE = 2e-12
INITIAL_OBJECT_ALPHA = .8


def tetra_quality(points, facets):
    tets = points[facets]
    determinants = np.abs(np.linalg.det(tets[:, 1:] - tets[:, :1]))
    squares = np.sum((tets[:, EDGES[:, 0]] - tets[:, EDGES[:, 1]]) ** 2, axis=-1)
    assert np.all(determinants > 0) and np.isclose(determinants.sum() / 6, 1, atol=1e-12)
    return np.sqrt(2) * determinants / squares.mean(axis=1) ** 1.5


def point_triangle_squared_distances(point, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u, v, w = b - a, c - a, point - a
    uu, uv, vv = np.sum(u * u, axis=1), np.sum(u * v, axis=1), np.sum(v * v, axis=1)
    wu, wv = np.sum(w * u, axis=1), np.sum(w * v, axis=1)
    denominator = uu * vv - uv ** 2
    s = (wu * vv - wv * uv) / denominator
    t = (wv * uu - wu * uv) / denominator
    projection_inside = (s >= 0) & (t >= 0) & (s + t <= 1)
    residual = w - s[:, None] * u - t[:, None] * v
    best = np.where(projection_inside, np.sum(residual ** 2, axis=1), np.inf)
    for start, end in ((a, b), (a, c), (b, c)):
        edge = end - start
        fraction = np.clip(np.sum((point - start) * edge, axis=1) / np.sum(edge ** 2, axis=1), 0, 1)
        squared = np.sum((point - start - fraction[:, None] * edge) ** 2, axis=1)
        best = np.minimum(best, squared)
    return best


def sphere_intersections(tets, surface):
    center = np.asarray(surface["center"])
    coefficients = np.linalg.solve(np.swapaxes(tets[:, 1:] - tets[:, :1], 1, 2),
                                   (center - tets[:, 0])[..., None])[..., 0]
    contains_center = np.all(coefficients >= -GEOMETRY_TOLERANCE, axis=1) & (coefficients.sum(axis=1) <= 1 + GEOMETRY_TOLERANCE)
    distances = np.full(len(tets), np.inf)
    for face in FACES:
        distances = np.minimum(distances, point_triangle_squared_distances(center, tets[:, face]))
    distances[contains_center] = 0
    return distances <= (surface["size"] + GEOMETRY_TOLERANCE) ** 2


def cube_intersections(tets, surface):
    local = (tets - surface["center"]) @ np.asarray(surface["rotation"])
    edge_vectors = local[:, EDGES[:, 1]] - local[:, EDGES[:, 0]]
    normals = np.stack([np.cross(local[:, f[1]] - local[:, f[0]],
                                 local[:, f[2]] - local[:, f[0]]) for f in FACES], axis=1)
    cube_axes = np.broadcast_to(np.eye(3), (len(tets), 3, 3))
    cross_axes = np.cross(edge_vectors[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 18, 3)
    axes = np.concatenate((cube_axes, normals, cross_axes), axis=1)
    lengths = np.linalg.norm(axes, axis=-1)
    axes = np.divide(axes, lengths[..., None], out=np.zeros_like(axes), where=lengths[..., None] > 1e-14)
    projections = np.einsum("ntc,nac->nat", local, axes)
    radius = surface["size"] * np.abs(axes).sum(axis=-1)
    overlap = ((projections.min(axis=-1) <= radius + GEOMETRY_TOLERANCE)
               & (projections.max(axis=-1) >= -radius - GEOMETRY_TOLERANCE))
    return np.all(overlap, axis=1)


def intersecting_tetrahedra(points, facets, surface):
    tets = points[facets]
    if surface["kind"] == "sphere":
        return sphere_intersections(tets, surface)
    if surface["kind"] == "cube":
        return cube_intersections(tets, surface)
    return np.min(level_set(points, surface)[facets], axis=1) <= GEOMETRY_TOLERANCE


def mesh_faces(facets, quality):
    faces = np.sort(facets[:, FACES].reshape(-1, 3), axis=1)
    owners = np.repeat(np.arange(len(facets)), 4)
    unique, inverse, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    assert np.max(counts) <= 2
    values = np.full(len(unique), np.inf)
    np.minimum.at(values, inverse, quality[owners])
    return unique, values, counts == 1


def unique_edges(facets):
    return np.unique(np.sort(facets[:, EDGES].reshape(-1, 2), axis=1), axis=0)


def box_segments():
    corners = np.array(list(product((0., 1.), repeat=3)))
    return np.array([[a, b] for a, b in combinations(corners, 2) if np.count_nonzero(a != b) == 1])


def analytic_curves(surface):
    center = np.asarray(surface["center"])
    if surface["kind"] == "cube":
        return [(segment * (2 * surface["size"]) - surface["size"]) @ np.asarray(surface["rotation"]).T + center
                for segment in box_segments()]
    if surface["kind"] == "plane":
        intersections = []
        for segment in box_segments():
            values = level_set(segment, surface)
            if values[0] * values[1] < 0:
                intersections.append(segment[0] + values[0] / (values[0] - values[1]) * (segment[1] - segment[0]))
        polygon = np.asarray(intersections)
        origin = polygon.mean(axis=0)
        normal = np.asarray(surface["normal"])
        u = polygon[0] - origin
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        angles = np.arctan2((polygon - origin) @ v, (polygon - origin) @ u)
        polygon = polygon[np.argsort(angles)]
        return [np.vstack((polygon, polygon[:1]))]
    angles = np.linspace(0, 2 * np.pi, 257)
    curves = []
    # Three sparse great circles give a readable reference without a dense grid.
    for i, j in ((0, 1), (0, 2), (1, 2)):
        curve = np.tile(center, (len(angles), 1))
        curve[:, i] += surface["size"] * np.cos(angles)
        curve[:, j] += surface["size"] * np.sin(angles)
        curves.append(curve)
    return curves


def analytic_polygons(surface):
    """Filled target surfaces, clipped to the domain for the plane."""
    center = np.asarray(surface["center"])
    size = surface["size"]
    if surface["kind"] == "plane":
        return [analytic_curves(surface)[0][:-1]]
    if surface["kind"] == "cube":
        polygons = []
        corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                local = np.zeros((4, 3))
                local[:, axis] = sign * size
                local[:, other] = corners * size
                polygon = local @ np.asarray(surface["rotation"]).T + center
                normal = np.cross(polygon[1] - polygon[0], polygon[2] - polygon[0])
                if normal @ (polygon.mean(axis=0) - center) < 0:
                    polygon = polygon[::-1]
                polygons.append(polygon)
        return polygons
    longitude = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    latitude = np.linspace(0, np.pi, 33)[1:-1, None]
    rings = center + size * np.stack((np.sin(latitude) * np.cos(longitude),
                                     np.sin(latitude) * np.sin(longitude),
                                     np.broadcast_to(np.cos(latitude), (len(latitude), len(longitude)))), axis=-1)
    north, south = center + [0, 0, size], center - [0, 0, size]
    polygons = []
    for j in range(len(longitude)):
        k = (j + 1) % len(longitude)
        polygons.append(np.array([north, rings[0, j], rings[0, k]]))
        for i in range(len(rings) - 1):
            polygons.append(np.array([rings[i, j], rings[i + 1, j], rings[i + 1, k], rings[i, k]]))
        polygons.append(np.array([rings[-1, j], south, rings[-1, k]]))
    return polygons


def draw_panel(ax, row, object_polygons, object_kind):
    points = row["points"]
    facets, q = row["facets"][row["retained"]], row["quality"][row["retained"]]
    faces, face_quality, boundary = mesh_faces(facets, q)
    unique_face_count = len(faces)
    if row["level"] == 0:
        colors = plt.get_cmap("plasma")(face_quality)
        colors[:, 3] = .025
        ax.add_collection3d(Poly3DCollection(points[faces], facecolors=colors,
                           edgecolors="none", zsort="average", shade=False, zorder=2))
        edges = unique_edges(facets)
        ax.add_collection3d(Line3DCollection(points[edges], colors=(.15, .19, .23, .26),
                                           linewidths=.40, zorder=3))
        ax.add_collection3d(Poly3DCollection(object_polygons, facecolors="#00b8cd",
                           edgecolors="#00b8cd" if object_kind == "sphere" else "#12313a",
                           linewidths=0 if object_kind == "sphere" else .7,
                           antialiaseds=False, shade=True, alpha=INITIAL_OBJECT_ALPHA,
                           zsort="average", zorder=4))
    else:
        face_quality = face_quality[boundary]
        faces = faces[boundary]
        colors = plt.get_cmap("plasma")(face_quality)
        ax.add_collection3d(Poly3DCollection(points[faces], facecolors=colors,
                           edgecolors="#25252b", linewidths=.38, alpha=1,
                           zsort="average", shade=False, zorder=2))
        pairs = np.array([[0, 1], [0, 2], [1, 2]])
        edges = np.unique(np.sort(faces[:, pairs].reshape(-1, 2), axis=1), axis=0)
    ax.add_collection3d(Line3DCollection(box_segments(), colors=(.30, .35, .39, .25), linewidths=.65, zorder=1))
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1))
    ax.set_proj_type("ortho")
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_box_aspect((1, 1, 1), zoom=1.10)
    ax.set_axis_off()
    texts = [ax.annotate(STAGES[row["level"]], xy=(.5, 1), xycoords="axes fraction",
                        xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=21)]
    labels = (f"Full mesh: {row['tetrahedra']} tetrahedra",
              f"Mean RMS fatness: {fatness_label(row['mean'])}",
              f"Minimum RMS fatness: {fatness_label(row['minimum'])}")
    for offset, label in zip((-22, -46, -70), labels):
        texts.append(ax.annotate(label, xy=(.5, 0), xycoords="axes fraction",
                                 xytext=(0, offset), textcoords="offset points",
                                 ha="center", va="top", fontsize=17))
    return texts, {"unique_faces_in_subcomplex": unique_face_count, "rendered_faces": len(faces),
                   "boundary_faces": int(boundary.sum()), "rendered_mesh_edges": len(edges)}


def plot_sequence(experiment, output):
    slug, shape = DATASETS[experiment["dataset"]]
    fig = plt.figure(figsize=(22, 7.3), facecolor="white")
    grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, .052],
                           left=.025, right=.955, bottom=.31, top=.82, wspace=.10)
    axes, texts, face_counts = [], [], []
    for index, row in enumerate(experiment["rows"]):
        ax = fig.add_subplot(grid[0, index], projection="3d", computed_zorder=False)
        panel_texts, count = draw_panel(ax, row, experiment["object_polygons"], experiment["surface"]["kind"])
        axes.append(ax)
        texts.extend(panel_texts)
        face_counts.append(count)
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="plasma"),
                       cax=fig.add_subplot(grid[0, 4]), ticks=np.linspace(0, 1, 6))
    bar.set_label("RMS fatness", fontsize=16, labelpad=11)
    bar.ax.tick_params(labelsize=14)
    bar.outline.set_linewidth(.6)
    title = f"Adaptive refinement near {shape} in 3D — {METHODS[experiment['method']]}"
    overall = fig.suptitle(title, fontsize=26, x=.5, y=.975)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in [overall, *texts]]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), title
    assert not any(box.overlaps(ax.get_window_extent(renderer)) for box in boxes for ax in axes), title
    path = output / "meshes" / f"d3_{slug}_{experiment['method']}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=.04,
                metadata={"Title": title, "Subject": "Saved experiments, levels 0–3; full-mesh RMS statistics; geometric object intersection",
                          "Creator": "reduced-cfk: generate_3d_figures.py"})
    plt.close(fig)
    pdf_text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
    assert METHODS[experiment["method"]] in pdf_text
    assert pdf_text.count("Full mesh:") == 4
    assert not any(comment in pdf_text for comment in ("Refinements:", "Statistics:", "Cyan:", "Shared-face"))
    for row in experiment["rows"]:
        assert STAGES[row["level"]] in pdf_text
        assert f"Full mesh: {row['tetrahedra']} tetrahedra" in pdf_text
        assert f"Mean RMS fatness: {fatness_label(row['mean'])}" in pdf_text
        assert f"Minimum RMS fatness: {fatness_label(row['minimum'])}" in pdf_text
    preview = output / "previews" / path.stem
    subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "3000", "-png", str(path), str(preview)], check=True)
    return {"file": str(path.relative_to(output)), "sha256": digest(path), "dataset": experiment["dataset"],
            "method": experiment["method"], "levels": [0, 1, 2, 3], "displayed_geometry": face_counts,
            "tetrahedra_in_displayed_subcomplex": [row["shown_tetrahedra"] for row in experiment["rows"]],
            "text_and_layout_checked": True}

