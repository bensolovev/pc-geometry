from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .io import build_statistical_outlier_filter, load_point_cloud, save_point_cloud
from .models import PreprocessingConfig
from .preprocess import preprocess_point_cloud
from .units import convert_length_values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load a point cloud and print basic metadata after preprocessing."
    )
    parser.add_argument("path", type=Path, help="Path to a point cloud file.")
    parser.add_argument("--center", action="store_true", help="Center coordinates around the centroid.")
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize coordinates into a unit cube.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Optional voxel size for downsampling.",
    )
    parser.add_argument(
        "--outlier-mean-k",
        type=int,
        default=None,
        help="PDAL statistical outlier filter neighborhood size.",
    )
    parser.add_argument(
        "--outlier-multiplier",
        type=float,
        default=None,
        help="PDAL statistical outlier filter threshold multiplier.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the processed point cloud.",
    )
    parser.add_argument(
        "--units",
        type=str,
        default="m",
        choices=("mm", "cm", "m"),
        help="Linear units used by the source cloud. Converted meter values are included in the summary.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        pdal_filters = build_statistical_outlier_filter(
            args.outlier_mean_k,
            args.outlier_multiplier,
        )
        cloud = load_point_cloud(args.path, pdal_filters=pdal_filters)
        processed = preprocess_point_cloud(
            cloud,
            PreprocessingConfig(
                center=args.center,
                normalize_to_unit_cube=args.normalize,
                voxel_size=args.voxel_size,
                outlier_mean_k=args.outlier_mean_k,
                outlier_multiplier=args.outlier_multiplier,
            ),
        )
        output_path = save_point_cloud(processed, args.output) if args.output else None
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "source_path": str(processed.metadata.source_path),
        "source_format": processed.metadata.source_format,
        "point_count": processed.metadata.point_count,
        "source_units": args.units.lower(),
        "bounds_min": processed.metadata.bounds.min_xyz.tolist(),
        "bounds_max": processed.metadata.bounds.max_xyz.tolist(),
        "bounds_span": processed.metadata.bounds.span_xyz.tolist(),
        "bounds_min_m": convert_length_values(processed.metadata.bounds.min_xyz, args.units).tolist(),
        "bounds_max_m": convert_length_values(processed.metadata.bounds.max_xyz, args.units).tolist(),
        "bounds_span_m": convert_length_values(processed.metadata.bounds.span_xyz, args.units).tolist(),
        "output_path": str(output_path) if output_path else None,
        "extras": processed.metadata.extras,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
