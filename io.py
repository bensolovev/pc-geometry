from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .errors import MissingDependencyError, PointCloudFormatError
from .models import Bounds3D, CloudMetadata, PointCloudData


PDAL_READER_BY_SUFFIX = {
    ".las": "readers.las",
    ".laz": "readers.las",
    ".ply": "readers.ply",
    ".pcd": "readers.pcd",
}
PDAL_WRITER_BY_SUFFIX = {
    ".las": "writers.las",
    ".laz": "writers.las",
    ".ply": "writers.ply",
    ".pcd": "writers.pcd",
}

NATIVE_READER_SUFFIXES = {".xyz"}
SUPPORTED_SUFFIXES = tuple(sorted((*PDAL_READER_BY_SUFFIX, *NATIVE_READER_SUFFIXES)))


def load_point_cloud(
    path: str | Path,
    *,
    pdal_filters: list[dict[str, Any]] | None = None,
) -> PointCloudData:
    source_path = Path(path).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    suffix = source_path.suffix.lower()
    if suffix in NATIVE_READER_SUFFIXES:
        xyz = _load_xyz_text(source_path)
        return _build_cloud(
            source_path=source_path,
            source_format=suffix.lstrip("."),
            xyz=xyz,
        )

    if suffix in PDAL_READER_BY_SUFFIX:
        points, pipeline = _load_with_pdal(source_path, pdal_filters=pdal_filters)
        return _build_cloud_from_structured_array(
            source_path=source_path,
            source_format=suffix.lstrip("."),
            points=points,
            pipeline_metadata=_extract_pipeline_metadata(pipeline),
        )

    supported = ", ".join(SUPPORTED_SUFFIXES)
    raise PointCloudFormatError(
        f"Unsupported point cloud format '{suffix}'. Supported formats: {supported}."
    )


def save_point_cloud(cloud: PointCloudData, path: str | Path) -> Path:
    output_path = Path(path).expanduser().resolve()
    suffix = output_path.suffix.lower()

    if suffix == ".xyz":
        np.savetxt(output_path, cloud.xyz, fmt="%.10f")
        return output_path

    writer_type = PDAL_WRITER_BY_SUFFIX.get(suffix)
    if writer_type is None:
        supported = ", ".join(sorted((*PDAL_WRITER_BY_SUFFIX, ".xyz")))
        raise PointCloudFormatError(
            f"Unsupported output format '{suffix}'. Supported formats: {supported}."
        )

    try:
        import pdal
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise MissingDependencyError(
            "PDAL is required to write LAS/LAZ/PLY/PCD files."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    structured = _cloud_to_structured_array(cloud)
    pipeline = pdal.Pipeline(
        json.dumps([{"type": writer_type, "filename": str(output_path)}]),
        arrays=[structured],
    )
    pipeline.execute()
    return output_path


def build_statistical_outlier_filter(
    mean_k: int | None,
    multiplier: float | None,
) -> list[dict[str, Any]]:
    if mean_k is None and multiplier is None:
        return []
    if mean_k is None or multiplier is None:
        raise ValueError("Both mean_k and multiplier are required for PDAL outlier filtering.")
    if mean_k <= 0:
        raise ValueError("mean_k must be positive.")
    if multiplier <= 0:
        raise ValueError("multiplier must be positive.")

    return [
        {
            "type": "filters.outlier",
            "method": "statistical",
            "mean_k": int(mean_k),
            "multiplier": float(multiplier),
        }
    ]


def _load_xyz_text(path: Path) -> np.ndarray:
    try:
        xyz = np.loadtxt(path, dtype=np.float64, usecols=(0, 1, 2))
    except ValueError as exc:
        raise PointCloudFormatError(
            f"Failed to parse XYZ file '{path}'. Expected at least 3 numeric columns."
        ) from exc

    xyz = np.atleast_2d(xyz)
    if xyz.shape[1] != 3:
        raise PointCloudFormatError(
            f"Invalid XYZ shape for '{path}'. Expected exactly 3 coordinate columns."
        )
    return xyz


def _load_with_pdal(
    path: Path,
    *,
    pdal_filters: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, Any]:
    try:
        import pdal
    except ImportError as exc:  # pragma: no cover - depends on runtime environment
        raise MissingDependencyError(
            "PDAL is required to read LAS/LAZ/PLY/PCD files. "
            "Install it with conda-forge or add the optional 'io' dependency."
        ) from exc

    pipeline_steps = [
        {"type": PDAL_READER_BY_SUFFIX[path.suffix.lower()], "filename": str(path)}
    ]
    if pdal_filters:
        pipeline_steps.extend(pdal_filters)
    pipeline_definition = json.dumps(pipeline_steps)
    pipeline = pdal.Pipeline(pipeline_definition)
    pipeline.execute()
    if not pipeline.arrays:
        raise PointCloudFormatError(f"PDAL returned no arrays for '{path}'.")

    points = pipeline.arrays[0]
    if len(points) == 0:
        raise PointCloudFormatError(f"Point cloud '{path}' is empty.")
    return points, pipeline


def _build_cloud_from_structured_array(
    source_path: Path,
    source_format: str,
    points: np.ndarray,
    pipeline_metadata: dict[str, Any],
) -> PointCloudData:
    names = tuple(points.dtype.names or ())
    required = {"X", "Y", "Z"}
    if not required.issubset(names):
        raise PointCloudFormatError(
            f"Point cloud '{source_path}' does not contain X/Y/Z coordinates."
        )

    xyz = np.column_stack(
        [
            np.asarray(points["X"], dtype=np.float64),
            np.asarray(points["Y"], dtype=np.float64),
            np.asarray(points["Z"], dtype=np.float64),
        ]
    )

    attributes = {
        name: np.asarray(points[name])
        for name in names
        if name not in {"X", "Y", "Z"}
    }
    cloud = _build_cloud(
        source_path=source_path,
        source_format=source_format,
        xyz=xyz,
        attributes=attributes,
    )
    cloud.metadata.extras.update(pipeline_metadata)
    return cloud


def _build_cloud(
    source_path: Path,
    source_format: str,
    xyz: np.ndarray,
    attributes: dict[str, np.ndarray] | None = None,
) -> PointCloudData:
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise PointCloudFormatError("Point coordinates must be a 2D array with shape (N, 3).")
    if len(xyz) == 0:
        raise PointCloudFormatError(f"Point cloud '{source_path}' is empty.")

    bounds = Bounds3D(
        min_xyz=np.min(xyz, axis=0),
        max_xyz=np.max(xyz, axis=0),
    )
    metadata = CloudMetadata(
        source_path=source_path,
        source_format=source_format,
        point_count=int(len(xyz)),
        dimensions=("X", "Y", "Z"),
        bounds=bounds,
    )
    return PointCloudData(
        xyz=xyz,
        metadata=metadata,
        attributes=attributes or {},
    )


def _extract_pipeline_metadata(pipeline: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    try:
        raw = pipeline.metadata
    except Exception:  # pragma: no cover - defensive path
        return metadata

    if isinstance(raw, str):
        try:
            metadata["pdal_metadata"] = json.loads(raw)
        except json.JSONDecodeError:
            metadata["pdal_metadata_raw"] = raw
    else:
        metadata["pdal_metadata"] = raw
    return metadata


def _cloud_to_structured_array(cloud: PointCloudData) -> np.ndarray:
    dtype_items = [("X", np.float64), ("Y", np.float64), ("Z", np.float64)]
    for name, values in cloud.attributes.items():
        dtype_items.append((name, values.dtype))

    structured = np.empty(cloud.metadata.point_count, dtype=dtype_items)
    structured["X"] = np.asarray(cloud.xyz[:, 0], dtype=np.float64)
    structured["Y"] = np.asarray(cloud.xyz[:, 1], dtype=np.float64)
    structured["Z"] = np.asarray(cloud.xyz[:, 2], dtype=np.float64)
    for name, values in cloud.attributes.items():
        structured[name] = values
    return structured
