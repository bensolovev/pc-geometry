from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class Bounds3D:
    min_xyz: np.ndarray
    max_xyz: np.ndarray

    @property
    def span_xyz(self) -> np.ndarray:
        return self.max_xyz - self.min_xyz


@dataclass(slots=True)
class CloudMetadata:
    source_path: Path
    source_format: str
    point_count: int
    dimensions: tuple[str, ...]
    bounds: Bounds3D
    crs: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PointCloudData:
    xyz: np.ndarray
    metadata: CloudMetadata
    attributes: dict[str, np.ndarray] = field(default_factory=dict)

    def copy(self) -> "PointCloudData":
        return PointCloudData(
            xyz=self.xyz.copy(),
            metadata=self.metadata,
            attributes={name: values.copy() for name, values in self.attributes.items()},
        )


@dataclass(slots=True)
class PreprocessingConfig:
    remove_non_finite: bool = True
    center: bool = False
    normalize_to_unit_cube: bool = False
    voxel_size: float | None = None
    outlier_mean_k: int | None = None
    outlier_multiplier: float | None = None
