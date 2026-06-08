from __future__ import annotations

import numpy as np


def linear_unit_scale_to_meters(units: str) -> float:
    key = units.lower()
    lookup = {
        "mm": 0.001,
        "cm": 0.01,
        "m": 1.0,
    }
    if key not in lookup:
        raise ValueError("units must be one of: mm, cm, m.")
    return lookup[key]


def convert_length_values(values: np.ndarray | list[float] | tuple[float, ...], units: str) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * linear_unit_scale_to_meters(units)


def convert_area_value(value: float, units: str) -> float:
    scale = linear_unit_scale_to_meters(units)
    return float(value) * (scale**2)


def convert_volume_value(value: float, units: str) -> float:
    scale = linear_unit_scale_to_meters(units)
    return float(value) * (scale**3)
