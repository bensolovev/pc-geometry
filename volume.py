from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import PointCloudData
from .stockpile import StockpileSegmentationResult

try:
    from scipy.spatial import Delaunay
except ImportError:  # pragma: no cover - fallback is exercised when SciPy is absent
    Delaunay = None


@dataclass(slots=True)
class StockpileVolumeResult:
    method: str
    cell_area: float
    footprint_area: float
    polygon_area: float
    mean_height: float
    max_height: float
    volume: float
    contributing_cell_count: int
    contributing_point_count: int = 0
    triangle_count: int = 0


def estimate_stockpile_volume(
    segmentation: StockpileSegmentationResult,
    cloud: PointCloudData | None = None,
    *,
    method: str = "grid_prism",
) -> StockpileVolumeResult:
    if method == "grid_prism":
        return _estimate_grid_prism_volume(segmentation)
    if method == "tin":
        if cloud is None:
            raise ValueError("cloud is required for TIN volume estimation.")
        return _estimate_tin_volume(cloud, segmentation)
    raise ValueError("Unsupported volume method. Expected 'grid_prism' or 'tin'.")


def _estimate_grid_prism_volume(
    segmentation: StockpileSegmentationResult,
) -> StockpileVolumeResult:
    cell_area = float(segmentation.cell_size**2)
    selected_relief = segmentation.relief[segmentation.cell_mask]
    selected_relief = selected_relief[np.isfinite(selected_relief)]
    selected_relief = np.maximum(selected_relief, 0.0)

    if selected_relief.size == 0:
        raise ValueError("No valid segmented cells available for volume estimation.")

    footprint_area = float(segmentation.selected_cell_count * cell_area)
    polygon_area = float(abs(_polygon_area(segmentation.boundary_polygon_xy)))
    volume = float(np.sum(selected_relief * cell_area))

    return StockpileVolumeResult(
        method="grid_prism",
        cell_area=cell_area,
        footprint_area=footprint_area,
        polygon_area=polygon_area,
        mean_height=float(np.mean(selected_relief)),
        max_height=float(np.max(selected_relief)),
        volume=volume,
        contributing_cell_count=int(selected_relief.size),
    )


def _estimate_tin_volume(
    cloud: PointCloudData,
    segmentation: StockpileSegmentationResult,
) -> StockpileVolumeResult:
    xy, relief = _extract_segmented_point_relief(cloud, segmentation)
    unique_xy, unique_relief = _collapse_duplicate_points(xy, relief)
    if len(unique_xy) < 3:
        raise ValueError("At least 3 unique segmented points are required for TIN volume estimation.")

    triangles = _delaunay_triangulation(unique_xy)
    if triangles.size == 0:
        raise ValueError("TIN triangulation failed to produce any triangles.")

    kept_triangles = _filter_triangles_inside_polygon(
        unique_xy,
        triangles,
        segmentation.boundary_polygon_xy,
    )
    if kept_triangles.size == 0:
        raise ValueError("No TIN triangles remained after boundary filtering.")

    triangle_xy = unique_xy[kept_triangles]
    triangle_relief = np.maximum(unique_relief[kept_triangles], 0.0)
    triangle_area = _triangle_areas(triangle_xy)
    triangle_volume = triangle_area * np.mean(triangle_relief, axis=1)

    polygon_area = float(abs(_polygon_area(segmentation.boundary_polygon_xy)))
    footprint_area = float(np.sum(triangle_area))
    cell_area = float(segmentation.cell_size**2)

    return StockpileVolumeResult(
        method="tin",
        cell_area=cell_area,
        footprint_area=footprint_area,
        polygon_area=polygon_area,
        mean_height=float(np.mean(np.maximum(unique_relief, 0.0))),
        max_height=float(np.max(np.maximum(unique_relief, 0.0))),
        volume=float(np.sum(triangle_volume)),
        contributing_cell_count=int(segmentation.selected_cell_count),
        contributing_point_count=int(len(unique_xy)),
        triangle_count=int(len(kept_triangles)),
    )


def _extract_segmented_point_relief(
    cloud: PointCloudData,
    segmentation: StockpileSegmentationResult,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = cloud.xyz
    horizontal_axes = segmentation.horizontal_axes
    vertical_axis = segmentation.vertical_axis
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    base_surface = segmentation.base_surface
    rows, cols = base_surface.shape
    min_xy = segmentation.grid_min_xy
    cell_size = segmentation.cell_size

    ix = np.clip(
        np.floor((xy[:, 0] - min_xy[0]) / cell_size).astype(np.int32),
        0,
        cols - 1,
    )
    iy = np.clip(
        np.floor((xy[:, 1] - min_xy[1]) / cell_size).astype(np.int32),
        0,
        rows - 1,
    )

    point_mask = segmentation.point_mask
    point_xy = xy[point_mask]
    point_base = base_surface[iy[point_mask], ix[point_mask]]
    point_relief = z[point_mask] - point_base
    valid = np.isfinite(point_relief)

    return point_xy[valid], point_relief[valid]


def _collapse_duplicate_points(xy: np.ndarray, relief: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(np.asarray(xy, dtype=np.float64), decimals=12)
    relief = np.asarray(relief, dtype=np.float64)
    unique_xy, inverse = np.unique(rounded, axis=0, return_inverse=True)
    unique_relief = np.full(len(unique_xy), -np.inf, dtype=np.float64)
    np.maximum.at(unique_relief, inverse, relief)
    return unique_xy, unique_relief


def _delaunay_triangulation(points_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if len(points) < 3:
        return np.empty((0, 3), dtype=np.int32)
    if Delaunay is not None:
        triangulation = Delaunay(points)
        return np.asarray(triangulation.simplices, dtype=np.int32)

    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    center = (min_xy + max_xy) * 0.5
    extent = float(np.max(max_xy - min_xy))
    scale = max(extent * 20.0, 1.0)
    supertriangle = np.array(
        [
            [center[0] - 2.0 * scale, center[1] - scale],
            [center[0], center[1] + 2.0 * scale],
            [center[0] + 2.0 * scale, center[1] - scale],
        ],
        dtype=np.float64,
    )

    all_points = np.vstack([points, supertriangle])
    super_indices = (len(points), len(points) + 1, len(points) + 2)
    triangles: list[tuple[int, int, int]] = [super_indices]

    for point_index in range(len(points)):
        point = all_points[point_index]
        bad_triangles: list[tuple[int, int, int]] = []
        for triangle in triangles:
            if _point_in_circumcircle(point, all_points[list(triangle)]):
                bad_triangles.append(triangle)

        edge_counts: dict[tuple[int, int], int] = {}
        for triangle in bad_triangles:
            for edge in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
                canonical = tuple(sorted(edge))
                edge_counts[canonical] = edge_counts.get(canonical, 0) + 1

        triangles = [triangle for triangle in triangles if triangle not in bad_triangles]
        boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]

        for edge in boundary_edges:
            candidate = (edge[0], edge[1], point_index)
            if _triangle_signed_area(all_points[list(candidate)]) < 0.0:
                candidate = (edge[1], edge[0], point_index)
            triangles.append(candidate)

    final_triangles = [
        triangle
        for triangle in triangles
        if all(index < len(points) for index in triangle)
        and abs(_triangle_signed_area(points[list(triangle)])) > 1e-12
    ]

    if not final_triangles:
        return np.empty((0, 3), dtype=np.int32)
    return np.asarray(final_triangles, dtype=np.int32)


def _point_in_circumcircle(point: np.ndarray, triangle_xy: np.ndarray) -> bool:
    ax = triangle_xy[0, 0] - point[0]
    ay = triangle_xy[0, 1] - point[1]
    bx = triangle_xy[1, 0] - point[0]
    by = triangle_xy[1, 1] - point[1]
    cx = triangle_xy[2, 0] - point[0]
    cy = triangle_xy[2, 1] - point[1]

    det = (
        (ax * ax + ay * ay) * (bx * cy - by * cx)
        - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx)
    )
    orientation = _triangle_signed_area(triangle_xy)
    return det > 1e-12 if orientation > 0.0 else det < -1e-12


def _triangle_signed_area(triangle_xy: np.ndarray) -> float:
    a, b, c = triangle_xy
    return 0.5 * float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _filter_triangles_inside_polygon(
    points_xy: np.ndarray,
    triangles: np.ndarray,
    polygon_xy: np.ndarray,
) -> np.ndarray:
    triangle_xy = points_xy[triangles]
    centroids = np.mean(triangle_xy, axis=1)
    inside = _points_in_polygon(centroids, polygon_xy)
    return triangles[inside]


def _triangle_areas(triangle_xy: np.ndarray) -> np.ndarray:
    a = triangle_xy[:, 0, :]
    b = triangle_xy[:, 1, :]
    c = triangle_xy[:, 2, :]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return 0.5 * np.abs(cross)


def _points_in_polygon(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    inside = np.zeros(len(points_xy), dtype=bool)

    x0 = polygon[:, 0]
    y0 = polygon[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)

    for idx in range(len(polygon)):
        intersects = ((y0[idx] > y) != (y1[idx] > y)) & (
            x < (x1[idx] - x0[idx]) * (y - y0[idx]) / ((y1[idx] - y0[idx]) + 1e-12) + x0[idx]
        )
        inside ^= intersects
    return inside


def _polygon_area(polygon_xy: np.ndarray) -> float:
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError("polygon_xy must have shape (N, 2).")
    if len(polygon) < 3:
        return 0.0

    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
