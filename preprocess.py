from __future__ import annotations

import numpy as np

from .models import Bounds3D, CloudMetadata, PointCloudData, PreprocessingConfig


def preprocess_point_cloud(
    cloud: PointCloudData,
    config: PreprocessingConfig | None = None,
) -> PointCloudData:
    config = config or PreprocessingConfig()
    result = cloud.copy()

    if config.remove_non_finite:
        result = remove_non_finite_points(result)
    if config.center:
        result = center_cloud(result)
    if config.normalize_to_unit_cube:
        result = normalize_to_unit_cube(result)
    if config.voxel_size is not None:
        result = voxel_downsample(result, voxel_size=config.voxel_size)

    return result


def remove_non_finite_points(cloud: PointCloudData) -> PointCloudData:
    mask = np.all(np.isfinite(cloud.xyz), axis=1)
    mask &= np.ones(len(cloud.xyz), dtype=bool)
    for values in cloud.attributes.values():
        if np.issubdtype(values.dtype, np.floating):
            mask &= np.isfinite(values)

    return _slice_cloud(cloud, mask)


def center_cloud(cloud: PointCloudData) -> PointCloudData:
    centered = cloud.copy()
    centered.xyz = centered.xyz - centered.xyz.mean(axis=0, keepdims=True)
    centered.metadata = _updated_metadata(centered.metadata, centered.xyz)
    centered.metadata.extras["preprocessing.centered"] = True
    return centered


def normalize_to_unit_cube(cloud: PointCloudData) -> PointCloudData:
    normalized = cloud.copy()
    bounds = normalized.metadata.bounds
    span = bounds.span_xyz.astype(np.float64)
    max_span = float(np.max(span))
    if max_span <= 0.0:
        return normalized

    normalized.xyz = (normalized.xyz - bounds.min_xyz) / max_span
    normalized.metadata = _updated_metadata(normalized.metadata, normalized.xyz)
    normalized.metadata.extras["preprocessing.normalized_to_unit_cube"] = True
    return normalized


def voxel_downsample(cloud: PointCloudData, voxel_size: float) -> PointCloudData:
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive.")

    origin = cloud.xyz.min(axis=0)
    voxel_indices = np.floor((cloud.xyz - origin) / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
    keep = np.sort(unique_idx)
    downsampled = _slice_cloud(cloud, keep)
    downsampled.metadata.extras["preprocessing.voxel_size"] = voxel_size
    return downsampled


def _slice_cloud(cloud: PointCloudData, indices: np.ndarray) -> PointCloudData:
    sliced_xyz = cloud.xyz[indices]
    sliced_attributes = {
        name: values[indices]
        for name, values in cloud.attributes.items()
    }
    metadata = _updated_metadata(cloud.metadata, sliced_xyz)
    return PointCloudData(xyz=sliced_xyz, metadata=metadata, attributes=sliced_attributes)


def _updated_metadata(metadata: CloudMetadata, xyz: np.ndarray) -> CloudMetadata:
    bounds = Bounds3D(
        min_xyz=np.min(xyz, axis=0),
        max_xyz=np.max(xyz, axis=0),
    )
    return CloudMetadata(
        source_path=metadata.source_path,
        source_format=metadata.source_format,
        point_count=int(len(xyz)),
        dimensions=metadata.dimensions,
        bounds=bounds,
        crs=metadata.crs,
        extras=dict(metadata.extras),
    )
