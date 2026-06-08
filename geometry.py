from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .models import PointCloudData
from .stockpile import StockpileSegmentationResult
from .volume import (
    _collapse_duplicate_points,
    _delaunay_triangulation,
    _filter_triangles_inside_polygon,
    _triangle_areas,
)


@dataclass(slots=True)
class StockpileGeometryResult:
    point_count: int
    length: float
    width: float
    height: float
    bbox_span_x: float
    bbox_span_y: float
    principal_length: float
    principal_width: float
    principal_azimuth_deg: float
    surface_area: float
    projected_area: float
    triangle_count: int
    mean_slope_deg: float
    max_slope_deg: float
    mean_normal_xyz: np.ndarray
    normal_sample_count: int
    mean_curvature: float
    max_curvature: float
    mean_roughness: float
    max_roughness: float


def build_stockpile_tin_surface(
    cloud: PointCloudData,
    segmentation: StockpileSegmentationResult,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = cloud.xyz[segmentation.point_mask]
    if len(xyz) == 0:
        raise ValueError("No segmented points available for TIN surface estimation.")

    horizontal_axes = segmentation.horizontal_axes
    vertical_axis = segmentation.vertical_axis
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    unique_xy, unique_z = _collapse_duplicate_points(xy, z)
    if len(unique_xy) < 3:
        raise ValueError("At least 3 unique segmented points are required for surface triangulation.")

    triangles = _delaunay_triangulation(unique_xy)
    if triangles.size == 0:
        raise ValueError("Surface triangulation failed to produce any triangles.")

    kept_triangles = _filter_triangles_inside_polygon(
        unique_xy,
        triangles,
        segmentation.boundary_polygon_xy,
    )
    if kept_triangles.size == 0:
        raise ValueError("No surface triangles remained after boundary filtering.")

    surface_xyz = np.zeros((len(unique_xy), 3), dtype=np.float64)
    surface_xyz[:, horizontal_axes[0]] = unique_xy[:, 0]
    surface_xyz[:, horizontal_axes[1]] = unique_xy[:, 1]
    surface_xyz[:, vertical_axis] = unique_z
    return surface_xyz, kept_triangles.astype(np.int32, copy=False)


def estimate_stockpile_geometry(
    cloud: PointCloudData,
    segmentation: StockpileSegmentationResult,
) -> StockpileGeometryResult:
    xyz = cloud.xyz[segmentation.point_mask]
    if len(xyz) == 0:
        raise ValueError("No segmented points available for geometry estimation.")

    horizontal_axes = segmentation.horizontal_axes
    vertical_axis = segmentation.vertical_axis
    xy = xyz[:, horizontal_axes]
    z = xyz[:, vertical_axis]

    bbox_min = np.min(xy, axis=0)
    bbox_max = np.max(xy, axis=0)
    bbox_span = bbox_max - bbox_min
    length = float(max(bbox_span))
    width = float(min(bbox_span))
    height = float(np.max(z) - np.min(z))

    principal_length, principal_width, azimuth_deg = _estimate_principal_axes(xy)
    surface_area, projected_area, triangle_count = _estimate_surface_area(cloud, segmentation)
    (
        mean_slope_deg,
        max_slope_deg,
        mean_normal_xyz,
        normal_sample_count,
        mean_curvature,
        max_curvature,
        mean_roughness,
        max_roughness,
    ) = _estimate_normal_metrics(
        xyz,
        vertical_axis=vertical_axis,
    )

    return StockpileGeometryResult(
        point_count=int(len(xyz)),
        length=length,
        width=width,
        height=height,
        bbox_span_x=float(bbox_span[0]),
        bbox_span_y=float(bbox_span[1]),
        principal_length=principal_length,
        principal_width=principal_width,
        principal_azimuth_deg=azimuth_deg,
        surface_area=surface_area,
        projected_area=projected_area,
        triangle_count=triangle_count,
        mean_slope_deg=mean_slope_deg,
        max_slope_deg=max_slope_deg,
        mean_normal_xyz=mean_normal_xyz,
        normal_sample_count=normal_sample_count,
        mean_curvature=mean_curvature,
        max_curvature=max_curvature,
        mean_roughness=mean_roughness,
        max_roughness=max_roughness,
    )


def _estimate_principal_axes(xy: np.ndarray) -> tuple[float, float, float]:
    centered = np.asarray(xy, dtype=np.float64) - np.mean(xy, axis=0, keepdims=True)
    if len(centered) < 2:
        return 0.0, 0.0, 0.0

    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]

    principal_axis = eigenvectors[:, 0]
    secondary_axis = eigenvectors[:, 1]
    principal_projection = centered @ principal_axis
    secondary_projection = centered @ secondary_axis

    principal_length = float(np.max(principal_projection) - np.min(principal_projection))
    principal_width = float(np.max(secondary_projection) - np.min(secondary_projection))

    azimuth_deg = math.degrees(math.atan2(principal_axis[1], principal_axis[0]))
    if azimuth_deg < 0.0:
        azimuth_deg += 180.0
    if azimuth_deg >= 180.0:
        azimuth_deg -= 180.0

    return principal_length, principal_width, float(azimuth_deg)


def _estimate_surface_area(
    cloud: PointCloudData,
    segmentation: StockpileSegmentationResult,
) -> tuple[float, float, int]:
    surface_xyz, kept_triangles = build_stockpile_tin_surface(cloud, segmentation)
    horizontal_axes = segmentation.horizontal_axes
    vertical_axis = segmentation.vertical_axis
    unique_xy = surface_xyz[:, horizontal_axes]
    unique_z = surface_xyz[:, vertical_axis]
    triangle_xy = unique_xy[kept_triangles]
    projected_area = float(np.sum(_triangle_areas(triangle_xy)))

    triangle_z = unique_z[kept_triangles]
    a3 = np.column_stack([triangle_xy[:, 0, :], triangle_z[:, 0]])
    b3 = np.column_stack([triangle_xy[:, 1, :], triangle_z[:, 1]])
    c3 = np.column_stack([triangle_xy[:, 2, :], triangle_z[:, 2]])
    cross = np.cross(b3 - a3, c3 - a3)
    surface_area = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))

    return surface_area, projected_area, int(len(kept_triangles))


def _estimate_normal_metrics(
    xyz: np.ndarray,
    *,
    vertical_axis: int,
    k_neighbors: int = 12,
) -> tuple[float, float, np.ndarray, int, float, float, float, float]:
    points = np.asarray(xyz, dtype=np.float64)
    sample_count = len(points)
    if sample_count < 3:
        raise ValueError("At least 3 segmented points are required for normal estimation.")

    k = max(3, min(k_neighbors, sample_count))
    tree = cKDTree(points)
    _, neighbor_indices = tree.query(points, k=k)
    neighbor_indices = np.atleast_2d(neighbor_indices)

    normals = np.zeros((sample_count, 3), dtype=np.float64)
    curvatures = np.zeros(sample_count, dtype=np.float64)
    roughness = np.zeros(sample_count, dtype=np.float64)
    for idx, indices in enumerate(neighbor_indices):
        neighborhood = points[indices]
        centered = neighborhood - np.mean(neighborhood, axis=0, keepdims=True)
        covariance = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, np.argmin(eigenvalues)]
        if normal[vertical_axis] < 0.0:
            normal = -normal
        normals[idx] = normal / (np.linalg.norm(normal) + 1e-12)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        denom = float(np.sum(eigenvalues))
        curvatures[idx] = 0.0 if denom <= 1e-12 else float(eigenvalues[0] / denom)
        signed_distances = centered @ normals[idx]
        roughness[idx] = float(np.sqrt(np.mean(signed_distances**2)))

    vertical_component = np.clip(normals[:, vertical_axis], -1.0, 1.0)
    slopes_deg = np.degrees(np.arccos(np.abs(vertical_component)))

    mean_normal = np.mean(normals, axis=0)
    mean_normal = mean_normal / (np.linalg.norm(mean_normal) + 1e-12)
    if mean_normal[vertical_axis] < 0.0:
        mean_normal = -mean_normal

    return (
        float(np.mean(slopes_deg)),
        float(np.max(slopes_deg)),
        mean_normal.astype(np.float64),
        int(sample_count),
        float(np.mean(curvatures)),
        float(np.max(curvatures)),
        float(np.mean(roughness)),
        float(np.max(roughness)),
    )
