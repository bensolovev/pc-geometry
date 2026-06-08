from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .errors import MissingDependencyError
from .models import PointCloudData


@dataclass(slots=True)
class StockpileSegmentationConfig:
    up_axis: str = "z"
    cell_size: float = 0.25
    height_threshold: float = 0.2
    point_height_threshold: float | None = None
    min_region_cells: int = 9
    connectivity: int = 8
    edge_band_cells: int = 2
    edge_percentile: float = 10.0
    ray_count: int = 72
    boundary_relief_ratio: float = 0.22
    boundary_min_relief: float | None = None
    radial_smoothing_window: int = 5
    boundary_expand_factor: float = 1.0
    max_radius: float | None = None
    enable_sparse_fallback: bool = True
    sparse_fallback_ratio: float = 0.35


@dataclass(slots=True)
class StockpileSegmentationResult:
    point_mask: np.ndarray
    cell_mask: np.ndarray
    boundary_mask: np.ndarray
    base_surface: np.ndarray
    relief: np.ndarray
    grid_min_xy: np.ndarray
    horizontal_axes: tuple[int, int]
    vertical_axis: int
    cell_size: float
    selected_label: int
    seed_cell: tuple[int, int]
    boundary_polygon_xy: np.ndarray
    selected_cell_count: int
    selected_point_count: int
    peak_height: float


@dataclass(slots=True)
class StockpileDebugArtifacts:
    debug_dir: Path
    base_surface_path: Path
    relief_path: Path
    cell_mask_path: Path
    boundary_mask_path: Path
    boundary_polygon_path: Path
    seed_path: Path
    summary_path: Path
    base_surface_png_path: Path | None = None
    relief_png_path: Path | None = None
    cell_mask_png_path: Path | None = None


@dataclass(slots=True)
class ManualStockpileConfig:
    up_axis: str = "z"
    cell_size: float = 0.25
    point_height_threshold: float = 0.0
    peak_point_xyz: np.ndarray | None = None
    base_points_xyz: np.ndarray | None = None


@dataclass(slots=True)
class SuggestedManualPoints:
    peak_point_xyz: np.ndarray
    base_points_xyz: np.ndarray
    horizontal_axes: tuple[int, int]
    vertical_axis: int


@dataclass(slots=True)
class FullCloudSegmentationConfig:
    up_axis: str = "z"
    cell_size: float = 0.25
    base_height_percentile: float = 0.0


def segment_stockpile(
    cloud: PointCloudData,
    config: StockpileSegmentationConfig | None = None,
) -> StockpileSegmentationResult:
    config = config or StockpileSegmentationConfig()
    _validate_config(config)

    xyz = cloud.xyz
    horizontal_axes, vertical_axis = resolve_axes(config.up_axis)
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)

    cols = int(np.floor((max_xy[0] - min_xy[0]) / config.cell_size)) + 1
    rows = int(np.floor((max_xy[1] - min_xy[1]) / config.cell_size)) + 1

    ix = np.clip(
        np.floor((xy[:, 0] - min_xy[0]) / config.cell_size).astype(np.int32),
        0,
        cols - 1,
    )
    iy = np.clip(
        np.floor((xy[:, 1] - min_xy[1]) / config.cell_size).astype(np.int32),
        0,
        rows - 1,
    )
    flat = iy * cols + ix

    min_z = np.full((rows, cols), np.inf, dtype=np.float64)
    max_z = np.full((rows, cols), -np.inf, dtype=np.float64)
    occupancy = np.zeros((rows, cols), dtype=np.int32)

    np.minimum.at(min_z.ravel(), flat, z)
    np.maximum.at(max_z.ravel(), flat, z)
    np.add.at(occupancy.ravel(), flat, 1)

    valid_cells = occupancy > 0
    base_surface = estimate_base_surface(
        min_z=min_z,
        valid_cells=valid_cells,
        edge_band_cells=config.edge_band_cells,
        edge_percentile=config.edge_percentile,
    )

    relief = np.where(valid_cells, max_z - base_surface, np.nan)
    seed_y, seed_x = find_peak_cell(relief, valid_cells, config.height_threshold)
    peak_height = float(relief[seed_y, seed_x])
    boundary_min_relief = (
        max(config.height_threshold, peak_height * config.boundary_relief_ratio)
        if config.boundary_min_relief is None
        else config.boundary_min_relief
    )
    max_radius_cells = (
        max(rows, cols)
        if config.max_radius is None
        else max(1, int(round(config.max_radius / config.cell_size)))
    )
    boundary_polygon = estimate_boundary_polygon(
        relief=relief,
        seed=(seed_y, seed_x),
        cell_size=config.cell_size,
        grid_min_xy=min_xy,
        ray_count=config.ray_count,
        min_relief=boundary_min_relief,
        max_radius_cells=max_radius_cells,
        smoothing_window=config.radial_smoothing_window,
        expand_factor=config.boundary_expand_factor,
    )
    cell_mask = polygon_to_mask(
        boundary_polygon,
        valid_cells=valid_cells,
        cell_size=config.cell_size,
        grid_min_xy=min_xy,
    )
    if config.enable_sparse_fallback:
        candidate_mask = connected_component_from_seed(
            valid_cells & (relief >= boundary_min_relief),
            seed=(seed_y, seed_x),
            connectivity=config.connectivity,
        )
        candidate_count = int(candidate_mask.sum())
        if candidate_count >= max(config.min_region_cells * 3, 10):
            if int(cell_mask.sum()) < int(np.ceil(candidate_count * config.sparse_fallback_ratio)):
                boundary_polygon = convex_hull(mask_to_points_xy(candidate_mask, config.cell_size, min_xy))
                cell_mask = polygon_to_mask(
                    boundary_polygon,
                    valid_cells=valid_cells,
                    cell_size=config.cell_size,
                    grid_min_xy=min_xy,
                )
    if int(cell_mask.sum()) < config.min_region_cells:
        raise ValueError(
            "Segmented region is too small. Try lowering the boundary threshold "
            "or increasing --max-radius."
        )

    boundary_mask = extract_boundary(cell_mask)
    point_height_threshold = (
        config.height_threshold
        if config.point_height_threshold is None
        else config.point_height_threshold
    )
    point_mask = cell_mask[iy, ix] & np.isfinite(base_surface[iy, ix])
    point_mask &= (z - base_surface[iy, ix]) >= point_height_threshold

    return StockpileSegmentationResult(
        point_mask=point_mask,
        cell_mask=cell_mask,
        boundary_mask=boundary_mask,
        base_surface=base_surface,
        relief=relief,
        grid_min_xy=min_xy,
        horizontal_axes=horizontal_axes,
        vertical_axis=vertical_axis,
        cell_size=config.cell_size,
        selected_label=0,
        seed_cell=(seed_y, seed_x),
        boundary_polygon_xy=boundary_polygon,
        selected_cell_count=int(cell_mask.sum()),
        selected_point_count=int(point_mask.sum()),
        peak_height=peak_height,
    )


def segment_stockpile_manual(
    cloud: PointCloudData,
    config: ManualStockpileConfig,
) -> StockpileSegmentationResult:
    if config.peak_point_xyz is None:
        raise ValueError("peak_point_xyz is required for manual segmentation.")
    if config.base_points_xyz is None or len(config.base_points_xyz) < 3:
        raise ValueError("At least 3 base points are required for manual segmentation.")
    if config.cell_size <= 0:
        raise ValueError("cell_size must be positive.")

    xyz = cloud.xyz
    horizontal_axes, vertical_axis = resolve_axes(config.up_axis)
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    peak_xyz = np.asarray(config.peak_point_xyz, dtype=np.float64)
    base_xyz = np.asarray(config.base_points_xyz, dtype=np.float64)
    peak_xy = peak_xyz[list(horizontal_axes)]
    base_xy = base_xyz[:, list(horizontal_axes)]
    base_z = base_xyz[:, vertical_axis]

    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    cols = int(np.floor((max_xy[0] - min_xy[0]) / config.cell_size)) + 1
    rows = int(np.floor((max_xy[1] - min_xy[1]) / config.cell_size)) + 1

    ix = np.clip(
        np.floor((xy[:, 0] - min_xy[0]) / config.cell_size).astype(np.int32),
        0,
        cols - 1,
    )
    iy = np.clip(
        np.floor((xy[:, 1] - min_xy[1]) / config.cell_size).astype(np.int32),
        0,
        rows - 1,
    )
    flat = iy * cols + ix

    max_z = np.full((rows, cols), -np.inf, dtype=np.float64)
    occupancy = np.zeros((rows, cols), dtype=np.int32)
    np.maximum.at(max_z.ravel(), flat, z)
    np.add.at(occupancy.ravel(), flat, 1)
    valid_cells = occupancy > 0

    plane_coeffs = fit_base_plane(base_xy, base_z)
    base_surface = evaluate_plane_on_grid(
        plane_coeffs=plane_coeffs,
        grid_shape=(rows, cols),
        cell_size=config.cell_size,
        grid_min_xy=min_xy,
        valid_cells=valid_cells,
    )
    relief = np.where(valid_cells, max_z - base_surface, np.nan)

    boundary_polygon = convex_hull(base_xy)
    cell_mask = polygon_to_mask(
        boundary_polygon,
        valid_cells=valid_cells,
        cell_size=config.cell_size,
        grid_min_xy=min_xy,
    )
    boundary_mask = extract_boundary(cell_mask)

    point_base = evaluate_plane_at_xy(xy, plane_coeffs)
    point_inside = points_in_polygon(
        xy[:, 0].reshape(-1, 1),
        xy[:, 1].reshape(-1, 1),
        boundary_polygon,
    ).ravel()
    point_mask = point_inside & ((z - point_base) >= config.point_height_threshold)

    peak_relief = float(
        peak_xyz[vertical_axis] - evaluate_plane_at_xy(peak_xy.reshape(1, 2), plane_coeffs)[0]
    )
    seed_y = int(np.clip(round((peak_xy[1] - min_xy[1]) / config.cell_size), 0, rows - 1))
    seed_x = int(np.clip(round((peak_xy[0] - min_xy[0]) / config.cell_size), 0, cols - 1))

    return StockpileSegmentationResult(
        point_mask=point_mask,
        cell_mask=cell_mask,
        boundary_mask=boundary_mask,
        base_surface=base_surface,
        relief=relief,
        grid_min_xy=min_xy,
        horizontal_axes=horizontal_axes,
        vertical_axis=vertical_axis,
        cell_size=config.cell_size,
        selected_label=0,
        seed_cell=(seed_y, seed_x),
        boundary_polygon_xy=boundary_polygon,
        selected_cell_count=int(cell_mask.sum()),
        selected_point_count=int(point_mask.sum()),
        peak_height=peak_relief,
    )


def suggest_manual_points(
    cloud: PointCloudData,
    *,
    up_axis: str = "z",
    ring_radius: float | None = None,
    base_point_count: int = 8,
    low_percentile: float = 20.0,
) -> SuggestedManualPoints:
    if base_point_count < 3:
        raise ValueError("base_point_count must be at least 3.")
    if not 0.0 <= low_percentile <= 100.0:
        raise ValueError("low_percentile must be between 0 and 100.")

    xyz = cloud.xyz
    horizontal_axes, vertical_axis = resolve_axes(up_axis)
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    peak_index = int(np.argmax(z))
    peak_xyz = xyz[peak_index].copy()
    peak_xy = xy[peak_index]

    spans = np.max(xy, axis=0) - np.min(xy, axis=0)
    default_radius = max(float(np.linalg.norm(spans)) * 0.35, 1e-6)
    radius = default_radius if ring_radius is None else float(ring_radius)
    if radius <= 0:
        raise ValueError("ring_radius must be positive.")

    distances = np.linalg.norm(xy - peak_xy, axis=1)
    lower = radius * 0.7
    upper = radius * 1.3
    ring_mask = (distances >= lower) & (distances <= upper)
    if not np.any(ring_mask):
        raise ValueError("No candidate points found in the requested base ring.")

    ring_xyz = xyz[ring_mask]
    ring_xy = xy[ring_mask]
    ring_z = z[ring_mask]
    z_cutoff = float(np.percentile(ring_z, low_percentile))
    low_mask = ring_z <= z_cutoff
    if np.count_nonzero(low_mask) < base_point_count:
        low_mask = np.ones(len(ring_xyz), dtype=bool)

    candidate_xyz = ring_xyz[low_mask]
    candidate_xy = ring_xy[low_mask]
    candidate_angles = np.arctan2(candidate_xy[:, 1] - peak_xy[1], candidate_xy[:, 0] - peak_xy[0])
    target_angles = np.linspace(-np.pi, np.pi, num=base_point_count, endpoint=False)

    selected_indices: list[int] = []
    used = np.zeros(len(candidate_xyz), dtype=bool)
    for target_angle in target_angles:
        diffs = np.abs(np.angle(np.exp(1j * (candidate_angles - target_angle))))
        order = np.argsort(diffs)
        for idx in order:
            if not used[idx]:
                used[idx] = True
                selected_indices.append(int(idx))
                break

    base_points_xyz = candidate_xyz[selected_indices]
    return SuggestedManualPoints(
        peak_point_xyz=peak_xyz,
        base_points_xyz=base_points_xyz,
        horizontal_axes=horizontal_axes,
        vertical_axis=vertical_axis,
    )


def segment_full_cloud_object(
    cloud: PointCloudData,
    config: FullCloudSegmentationConfig | None = None,
) -> StockpileSegmentationResult:
    config = config or FullCloudSegmentationConfig()
    if config.cell_size <= 0:
        raise ValueError("cell_size must be positive.")
    if not 0.0 <= config.base_height_percentile <= 100.0:
        raise ValueError("base_height_percentile must be between 0 and 100.")

    xyz = cloud.xyz
    horizontal_axes, vertical_axis = resolve_axes(config.up_axis)
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    cols = int(np.floor((max_xy[0] - min_xy[0]) / config.cell_size)) + 1
    rows = int(np.floor((max_xy[1] - min_xy[1]) / config.cell_size)) + 1

    ix = np.clip(
        np.floor((xy[:, 0] - min_xy[0]) / config.cell_size).astype(np.int32),
        0,
        cols - 1,
    )
    iy = np.clip(
        np.floor((xy[:, 1] - min_xy[1]) / config.cell_size).astype(np.int32),
        0,
        rows - 1,
    )
    flat = iy * cols + ix

    max_z = np.full((rows, cols), -np.inf, dtype=np.float64)
    occupancy = np.zeros((rows, cols), dtype=np.int32)
    np.maximum.at(max_z.ravel(), flat, z)
    np.add.at(occupancy.ravel(), flat, 1)
    valid_cells = occupancy > 0

    base_height = float(np.percentile(z, config.base_height_percentile))
    base_surface = np.full((rows, cols), np.nan, dtype=np.float64)
    base_surface[valid_cells] = base_height
    relief = np.where(valid_cells, np.maximum(max_z - base_height, 0.0), np.nan)

    boundary_polygon = convex_hull(xy.astype(np.float64))
    cell_mask = polygon_to_mask(
        boundary_polygon,
        valid_cells=valid_cells,
        cell_size=config.cell_size,
        grid_min_xy=min_xy,
    )
    boundary_mask = extract_boundary(cell_mask)

    peak_index = int(np.argmax(z))
    seed_y = int(iy[peak_index])
    seed_x = int(ix[peak_index])

    return StockpileSegmentationResult(
        point_mask=np.ones(len(xyz), dtype=bool),
        cell_mask=cell_mask,
        boundary_mask=boundary_mask,
        base_surface=base_surface,
        relief=relief,
        grid_min_xy=min_xy,
        horizontal_axes=horizontal_axes,
        vertical_axis=vertical_axis,
        cell_size=config.cell_size,
        selected_label=0,
        seed_cell=(seed_y, seed_x),
        boundary_polygon_xy=boundary_polygon,
        selected_cell_count=int(cell_mask.sum()),
        selected_point_count=int(len(xyz)),
        peak_height=float(np.max(z) - base_height),
    )

def shift_array(arr: np.ndarray, dy: int, dx: int, fill_value: float) -> np.ndarray:
    out = np.full_like(arr, fill_value)
    y_src_start = max(0, -dy)
    y_src_end = arr.shape[0] - max(0, dy)
    x_src_start = max(0, -dx)
    x_src_end = arr.shape[1] - max(0, dx)

    y_dst_start = max(0, dy)
    y_dst_end = y_dst_start + (y_src_end - y_src_start)
    x_dst_start = max(0, dx)
    x_dst_end = x_dst_start + (x_src_end - x_src_start)

    if y_src_end > y_src_start and x_src_end > x_src_start:
        out[y_dst_start:y_dst_end, x_dst_start:x_dst_end] = arr[
            y_src_start:y_src_end, x_src_start:x_src_end
        ]
    return out


def resolve_axes(up_axis: str) -> tuple[tuple[int, int], int]:
    axis_lookup = {"x": 0, "y": 1, "z": 2}
    key = up_axis.lower()
    if key not in axis_lookup:
        raise ValueError("up_axis must be one of: x, y, z.")
    vertical_axis = axis_lookup[key]
    horizontal_axes = tuple(index for index in range(3) if index != vertical_axis)
    return (int(horizontal_axes[0]), int(horizontal_axes[1])), int(vertical_axis)


def connected_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, dict[int, int]]:
    labels = np.full(mask.shape, -1, dtype=np.int32)
    counts: dict[int, int] = {}
    label = 0
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    for start_y, start_x in np.argwhere(mask):
        if labels[start_y, start_x] != -1:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        labels[start_y, start_x] = label
        count = 0

        while queue:
            y, x = queue.popleft()
            count += 1
            for dy, dx in offsets:
                ny = y + dy
                nx = x + dx
                if ny < 0 or nx < 0 or ny >= mask.shape[0] or nx >= mask.shape[1]:
                    continue
                if not mask[ny, nx] or labels[ny, nx] != -1:
                    continue
                labels[ny, nx] = label
                queue.append((ny, nx))

        counts[label] = count
        label += 1

    return labels, counts


def connected_component_from_seed(
    mask: np.ndarray,
    seed: tuple[int, int],
    connectivity: int = 8,
) -> np.ndarray:
    seed_y, seed_x = seed
    if seed_y < 0 or seed_x < 0 or seed_y >= mask.shape[0] or seed_x >= mask.shape[1]:
        raise ValueError("Seed is outside mask bounds.")
    if not mask[seed_y, seed_x]:
        return np.zeros_like(mask, dtype=bool)

    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    visited = np.zeros_like(mask, dtype=bool)
    component = np.zeros_like(mask, dtype=bool)
    queue: deque[tuple[int, int]] = deque([(seed_y, seed_x)])
    visited[seed_y, seed_x] = True

    while queue:
        y, x = queue.popleft()
        if not mask[y, x]:
            continue
        component[y, x] = True
        for dy, dx in offsets:
            ny = y + dy
            nx = x + dx
            if ny < 0 or nx < 0 or ny >= mask.shape[0] or nx >= mask.shape[1]:
                continue
            if visited[ny, nx]:
                continue
            visited[ny, nx] = True
            queue.append((ny, nx))

    return component


def estimate_base_surface(
    min_z: np.ndarray,
    valid_cells: np.ndarray,
    edge_band_cells: int,
    edge_percentile: float,
) -> np.ndarray:
    if edge_band_cells <= 0:
        raise ValueError("edge_band_cells must be positive.")
    if not 0.0 <= edge_percentile <= 100.0:
        raise ValueError("edge_percentile must be between 0 and 100.")

    edge_mask = np.zeros_like(valid_cells, dtype=bool)
    band = min(edge_band_cells, valid_cells.shape[0], valid_cells.shape[1])
    edge_mask[:band, :] = True
    edge_mask[-band:, :] = True
    edge_mask[:, :band] = True
    edge_mask[:, -band:] = True
    edge_mask &= valid_cells

    edge_values = min_z[edge_mask]
    if edge_values.size == 0:
        edge_values = min_z[valid_cells]
    cutoff = float(np.percentile(edge_values, edge_percentile))

    edge_y, edge_x = np.nonzero(edge_mask)
    candidate_mask = min_z[edge_y, edge_x] <= cutoff
    if int(candidate_mask.sum()) < 3:
        candidate_mask = np.ones_like(edge_y, dtype=bool)

    sample_y = edge_y[candidate_mask].astype(np.float64)
    sample_x = edge_x[candidate_mask].astype(np.float64)
    sample_z = min_z[edge_y[candidate_mask], edge_x[candidate_mask]].astype(np.float64)

    design = np.column_stack([sample_x, sample_y, np.ones_like(sample_x)])
    coeffs, *_ = np.linalg.lstsq(design, sample_z, rcond=None)

    yy, xx = np.indices(min_z.shape, dtype=np.float64)
    base_surface = coeffs[0] * xx + coeffs[1] * yy + coeffs[2]
    global_floor = float(np.min(sample_z))
    base_surface = np.maximum(base_surface, global_floor)
    base_surface = base_surface.astype(np.float64)
    base_surface[~valid_cells] = np.nan
    return base_surface


def fit_base_plane(base_xy: np.ndarray, base_z: np.ndarray) -> np.ndarray:
    design = np.column_stack([base_xy[:, 0], base_xy[:, 1], np.ones(len(base_xy))])
    coeffs, *_ = np.linalg.lstsq(design, base_z.astype(np.float64), rcond=None)
    return coeffs.astype(np.float64)


def evaluate_plane_at_xy(xy: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return coeffs[0] * xy[:, 0] + coeffs[1] * xy[:, 1] + coeffs[2]


def evaluate_plane_on_grid(
    plane_coeffs: np.ndarray,
    grid_shape: tuple[int, int],
    cell_size: float,
    grid_min_xy: np.ndarray,
    valid_cells: np.ndarray,
) -> np.ndarray:
    yy, xx = np.indices(grid_shape, dtype=np.float64)
    centers = np.column_stack(
        [
            grid_min_xy[0] + (xx.ravel() + 0.5) * cell_size,
            grid_min_xy[1] + (yy.ravel() + 0.5) * cell_size,
        ]
    )
    values = evaluate_plane_at_xy(centers, plane_coeffs).reshape(grid_shape)
    values[~valid_cells] = np.nan
    return values


def find_peak_cell(
    relief: np.ndarray,
    valid_cells: np.ndarray,
    min_height_threshold: float,
) -> tuple[int, int]:
    if not np.any(valid_cells):
        raise ValueError("Point cloud contains no occupied grid cells.")

    masked_relief = np.where(valid_cells, relief, -np.inf)
    flat_index = int(np.argmax(masked_relief))
    peak_height = float(masked_relief.ravel()[flat_index])
    if not np.isfinite(peak_height) or peak_height < min_height_threshold:
        raise ValueError(
            "No stockpile-like peak was found. Try lowering --height-threshold."
        )
    seed_y, seed_x = np.unravel_index(flat_index, relief.shape)
    return int(seed_y), int(seed_x)


def compute_relief_gradient(
    relief: np.ndarray,
    valid_cells: np.ndarray,
    window: int = 1,
) -> np.ndarray:
    if window <= 0:
        raise ValueError("gradient window must be positive.")

    filled = np.where(valid_cells, relief, np.nan)
    grad_x = np.zeros_like(filled, dtype=np.float64)
    grad_y = np.zeros_like(filled, dtype=np.float64)

    grad_x[:, window:-window] = (
        filled[:, 2 * window :] - filled[:, :-2 * window]
    ) / (2.0 * window)
    grad_y[window:-window, :] = (
        filled[2 * window :, :] - filled[:-2 * window, :]
    ) / (2.0 * window)

    gradient = np.sqrt(np.nan_to_num(grad_x) ** 2 + np.nan_to_num(grad_y) ** 2)
    gradient[~valid_cells] = np.nan
    return gradient


def estimate_boundary_polygon(
    relief: np.ndarray,
    seed: tuple[int, int],
    cell_size: float,
    grid_min_xy: np.ndarray,
    ray_count: int,
    min_relief: float,
    max_radius_cells: int,
    smoothing_window: int,
    expand_factor: float,
) -> np.ndarray:
    seed_y, seed_x = seed
    if not np.isfinite(relief[seed_y, seed_x]):
        raise ValueError("Seed cell does not have finite relief.")

    polygon_points: list[np.ndarray] = []
    for ray_index in range(ray_count):
        angle = 2.0 * np.pi * ray_index / ray_count
        profile = sample_relief_profile(
            relief=relief,
            seed=seed,
            angle=angle,
            max_radius_cells=max_radius_cells,
        )
        boundary_radius = detect_profile_boundary(
            profile,
            min_relief=min_relief,
            smoothing_window=smoothing_window,
        )
        boundary_radius *= expand_factor
        boundary_radius = min(boundary_radius, float(max_radius_cells))
        by = seed_y + np.sin(angle) * boundary_radius
        bx = seed_x + np.cos(angle) * boundary_radius
        polygon_points.append(cell_center_to_xy(by, bx, cell_size, grid_min_xy))

    return np.vstack(polygon_points)


def sample_relief_profile(
    relief: np.ndarray,
    seed: tuple[int, int],
    angle: float,
    max_radius_cells: int,
) -> np.ndarray:
    seed_y, seed_x = seed
    values: list[float] = [float(relief[seed_y, seed_x])]
    seen: set[tuple[int, int]] = {(seed_y, seed_x)}

    for step in range(1, max_radius_cells + 1):
        y = int(round(seed_y + np.sin(angle) * step))
        x = int(round(seed_x + np.cos(angle) * step))
        if y < 0 or x < 0 or y >= relief.shape[0] or x >= relief.shape[1]:
            break
        if (y, x) in seen:
            continue
        seen.add((y, x))
        value = relief[y, x]
        if not np.isfinite(value):
            break
        values.append(float(value))

    return np.asarray(values, dtype=np.float64)


def detect_profile_boundary(
    profile: np.ndarray,
    min_relief: float,
    smoothing_window: int,
) -> float:
    if len(profile) == 1:
        return 0.0

    smoothed = smooth_1d(profile, smoothing_window)
    if np.all(smoothed >= min_relief):
        threshold_idx = len(smoothed) - 1
    else:
        threshold_idx = int(np.argmax(smoothed < min_relief))
        if threshold_idx == 0:
            threshold_idx = 1

    cutoff = max(2, threshold_idx + 1)
    distances = np.arange(cutoff, dtype=np.float64)
    segment = smoothed[:cutoff]
    line = np.linspace(segment[0], segment[-1], num=cutoff)
    knee_idx = int(np.argmax(segment - line))
    boundary_idx = max(knee_idx, threshold_idx)
    return float(boundary_idx)


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) <= 2:
        return values.copy()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


def polygon_to_mask(
    polygon_xy: np.ndarray,
    valid_cells: np.ndarray,
    cell_size: float,
    grid_min_xy: np.ndarray,
) -> np.ndarray:
    yy, xx = np.indices(valid_cells.shape, dtype=np.float64)
    centers_x = grid_min_xy[0] + (xx + 0.5) * cell_size
    centers_y = grid_min_xy[1] + (yy + 0.5) * cell_size
    inside = points_in_polygon(centers_x, centers_y, polygon_xy)
    return valid_cells & inside


def mask_to_points_xy(
    mask: np.ndarray,
    cell_size: float,
    grid_min_xy: np.ndarray,
) -> np.ndarray:
    yy, xx = np.nonzero(mask)
    return np.column_stack(
        [
            grid_min_xy[0] + (xx + 0.5) * cell_size,
            grid_min_xy[1] + (yy + 0.5) * cell_size,
        ]
    ).astype(np.float64)


def points_in_polygon(
    x: np.ndarray,
    y: np.ndarray,
    polygon_xy: np.ndarray,
) -> np.ndarray:
    poly_x = polygon_xy[:, 0]
    poly_y = polygon_xy[:, 1]
    inside = np.zeros_like(x, dtype=bool)
    j = len(poly_x) - 1
    for i in range(len(poly_x)):
        intersects = ((poly_y[i] > y) != (poly_y[j] > y)) & (
            x
            < (poly_x[j] - poly_x[i]) * (y - poly_y[i]) / (poly_y[j] - poly_y[i] + 1e-12)
            + poly_x[i]
        )
        inside ^= intersects
        j = i
    return inside


def convex_hull(points_xy: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points_xy, dtype=np.float64), axis=0)
    if len(points) < 3:
        raise ValueError("At least 3 unique base points are required to build a boundary.")

    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = np.vstack(lower[:-1] + upper[:-1])
    return hull


def cell_center_to_xy(
    cell_y: float,
    cell_x: float,
    cell_size: float,
    grid_min_xy: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            grid_min_xy[0] + (cell_x + 0.5) * cell_size,
            grid_min_xy[1] + (cell_y + 0.5) * cell_size,
        ],
        dtype=np.float64,
    )


def extract_boundary(mask: np.ndarray) -> np.ndarray:
    boundary = np.zeros_like(mask, dtype=bool)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = shift_array(mask.astype(np.uint8), dy, dx, 0) > 0
        boundary |= mask & ~shifted
    return boundary


def fill_mask_holes(
    mask: np.ndarray,
    iterations: int = 1,
    min_neighbors: int = 5,
) -> np.ndarray:
    filled = mask.copy()
    for _ in range(iterations):
        neighbor_count = np.zeros_like(filled, dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neighbor_count += shift_array(filled.astype(np.int32), dy, dx, 0)
        additions = (~filled) & (neighbor_count >= min_neighbors)
        if not np.any(additions):
            break
        filled |= additions
    return filled


def subset_cloud(cloud: PointCloudData, point_mask: np.ndarray) -> PointCloudData:
    xyz = cloud.xyz[point_mask]
    attributes = {
        name: values[point_mask]
        for name, values in cloud.attributes.items()
    }
    metadata = cloud.metadata
    metadata_copy = type(metadata)(
        source_path=metadata.source_path,
        source_format=metadata.source_format,
        point_count=int(point_mask.sum()),
        dimensions=metadata.dimensions,
        bounds=type(metadata.bounds)(
            min_xyz=np.min(xyz, axis=0),
            max_xyz=np.max(xyz, axis=0),
        ),
        crs=metadata.crs,
        extras=dict(metadata.extras),
    )
    metadata_copy.extras["segmentation.stockpile"] = True
    return PointCloudData(xyz=xyz, metadata=metadata_copy, attributes=attributes)


def export_debug_artifacts(
    result: StockpileSegmentationResult,
    debug_dir: str | Path,
    *,
    render_png: bool = False,
) -> StockpileDebugArtifacts:
    output_dir = Path(debug_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_surface_path = output_dir / "base_surface.npy"
    relief_path = output_dir / "relief.npy"
    cell_mask_path = output_dir / "cell_mask.npy"
    boundary_mask_path = output_dir / "boundary_mask.npy"
    seed_path = output_dir / "seed_cell.json"
    summary_path = output_dir / "summary.json"

    np.save(base_surface_path, result.base_surface)
    np.save(relief_path, result.relief)
    boundary_polygon_path = output_dir / "boundary_polygon_xy.npy"
    np.save(cell_mask_path, result.cell_mask.astype(np.uint8))
    np.save(boundary_mask_path, result.boundary_mask.astype(np.uint8))
    np.save(boundary_polygon_path, result.boundary_polygon_xy)
    seed_path.write_text(
        json.dumps(
            {
                "seed_cell": list(result.seed_cell),
                "grid_origin_xy": result.grid_min_xy.tolist(),
                "cell_size": result.cell_size,
                "peak_height": result.peak_height,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(
            {
                "selected_cell_count": result.selected_cell_count,
                "selected_point_count": result.selected_point_count,
                "peak_height": result.peak_height,
                "seed_cell": list(result.seed_cell),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    artifacts = StockpileDebugArtifacts(
        debug_dir=output_dir,
        base_surface_path=base_surface_path,
        relief_path=relief_path,
        cell_mask_path=cell_mask_path,
        boundary_mask_path=boundary_mask_path,
        boundary_polygon_path=boundary_polygon_path,
        seed_path=seed_path,
        summary_path=summary_path,
    )

    if render_png:
        base_surface_png_path = output_dir / "base_surface.png"
        relief_png_path = output_dir / "relief.png"
        cell_mask_png_path = output_dir / "cell_mask.png"
        _render_debug_png(result.base_surface, base_surface_png_path, title="Base Surface")
        _render_debug_png(result.relief, relief_png_path, title="Relief")
        _render_debug_png(
            result.cell_mask.astype(np.float64),
            cell_mask_png_path,
            title="Cell Mask",
            seed_cell=result.seed_cell,
        )
        artifacts.base_surface_png_path = base_surface_png_path
        artifacts.relief_png_path = relief_png_path
        artifacts.cell_mask_png_path = cell_mask_png_path

    return artifacts


def _render_debug_png(
    image: np.ndarray,
    output_path: Path,
    *,
    title: str,
    seed_cell: tuple[int, int] | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise MissingDependencyError(
            "matplotlib is required for debug PNG rendering."
        ) from exc

    fig, ax = plt.subplots(figsize=(8, 6))
    masked = np.ma.masked_invalid(image)
    cmap = "viridis" if title != "Cell Mask" else "gray"
    im = ax.imshow(masked, origin="lower", cmap=cmap)
    if seed_cell is not None:
        ax.scatter([seed_cell[1]], [seed_cell[0]], c="red", s=30)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _validate_config(config: StockpileSegmentationConfig) -> None:
    if config.cell_size <= 0:
        raise ValueError("cell_size must be positive.")
    if config.height_threshold <= 0:
        raise ValueError("height_threshold must be positive.")
    if config.min_region_cells <= 0:
        raise ValueError("min_region_cells must be positive.")
    if config.connectivity not in {4, 8}:
        raise ValueError("connectivity must be 4 or 8.")
    if config.edge_band_cells <= 0:
        raise ValueError("edge_band_cells must be positive.")
    if not 0.0 <= config.edge_percentile <= 100.0:
        raise ValueError("edge_percentile must be between 0 and 100.")
    if config.ray_count < 8:
        raise ValueError("ray_count must be at least 8.")
    if config.boundary_relief_ratio <= 0 or config.boundary_relief_ratio > 1.0:
        raise ValueError("boundary_relief_ratio must be in the interval (0, 1].")
    if config.boundary_min_relief is not None and config.boundary_min_relief <= 0:
        raise ValueError("boundary_min_relief must be positive.")
    if config.radial_smoothing_window <= 0:
        raise ValueError("radial_smoothing_window must be positive.")
    if config.boundary_expand_factor <= 0:
        raise ValueError("boundary_expand_factor must be positive.")
    if config.max_radius is not None and config.max_radius <= 0:
        raise ValueError("max_radius must be positive.")
    if config.sparse_fallback_ratio <= 0:
        raise ValueError("sparse_fallback_ratio must be positive.")
