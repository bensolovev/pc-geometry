from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .io import build_statistical_outlier_filter, load_point_cloud, save_point_cloud
from .preprocess import preprocess_point_cloud
from .geometry import estimate_stockpile_geometry
from .models import PreprocessingConfig
from .stockpile import (
    FullCloudSegmentationConfig,
    ManualStockpileConfig,
    StockpileSegmentationConfig,
    export_debug_artifacts,
    segment_full_cloud_object,
    suggest_manual_points,
    segment_stockpile_manual,
    segment_stockpile,
    subset_cloud,
)
from .units import convert_area_value, convert_length_values, convert_volume_value
from .volume import estimate_stockpile_volume


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment a stockpile using a local-base height map on an XY grid."
    )
    parser.add_argument("path", type=Path, help="Path to a point cloud file.")
    parser.add_argument("--up-axis", type=str, default="z", help="Vertical axis of the cloud: x, y, or z.")
    parser.add_argument("--whole-cloud", action="store_true", help="Treat the entire cloud as one object and estimate volume without segmentation.")
    parser.add_argument("--base-height-percentile", type=float, default=0.0, help="Percentile of vertical coordinates used as the base plane in whole-cloud mode.")
    parser.add_argument("--peak", type=str, default=None, help="Manual peak point as x,y,z.")
    parser.add_argument("--base-point", action="append", default=None, help="Manual base point as x,y,z. Repeat the option for multiple points.")
    parser.add_argument("--suggest-manual", action="store_true", help="Suggest a peak and base points automatically and print them.")
    parser.add_argument("--use-suggested", action="store_true", help="Run manual segmentation using automatically suggested peak and base points.")
    parser.add_argument("--suggested-base-count", type=int, default=8, help="How many base points to suggest around the peak.")
    parser.add_argument("--suggested-ring-radius", type=float, default=None, help="Optional radius for suggested base points.")
    parser.add_argument("--suggested-low-percentile", type=float, default=20.0, help="Percentile used to choose low ring points as base candidates.")
    parser.add_argument("--voxel-size", type=float, default=None, help="Optional voxel downsampling size.")
    parser.add_argument("--outlier-mean-k", type=int, default=None, help="PDAL statistical outlier filter neighborhood size.")
    parser.add_argument("--outlier-multiplier", type=float, default=None, help="PDAL statistical outlier filter threshold multiplier.")
    parser.add_argument("--cell-size", type=float, default=0.25, help="XY grid cell size in source units.")
    parser.add_argument("--height-threshold", type=float, default=0.2, help="Minimum relief above local base to keep a cell.")
    parser.add_argument("--point-height-threshold", type=float, default=None, help="Minimum point height above local base inside selected cells.")
    parser.add_argument("--min-region-cells", type=int, default=9, help="Minimum connected-cell count for a valid stockpile.")
    parser.add_argument("--edge-band-cells", type=int, default=2, help="How many grid cells from the border are used to estimate the base level.")
    parser.add_argument("--edge-percentile", type=float, default=10.0, help="Percentile of edge-cell minimum heights used as the base level.")
    parser.add_argument("--max-radius", type=float, default=None, help="Optional maximum growth radius from the peak cell.")
    parser.add_argument("--ray-count", type=int, default=72, help="Number of radial profiles used to estimate the stockpile boundary.")
    parser.add_argument("--boundary-relief-ratio", type=float, default=0.22, help="If boundary relief is not set explicitly, use this fraction of peak relief.")
    parser.add_argument("--boundary-min-relief", type=float, default=None, help="Absolute relief level below which a ray boundary is considered reached.")
    parser.add_argument("--radial-smoothing-window", type=int, default=5, help="Smoothing window for radial relief profiles.")
    parser.add_argument("--boundary-expand-factor", type=float, default=1.0, help="Multiply detected radial boundary distances by this factor.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save segmented stockpile points.")
    parser.add_argument("--report-path", type=Path, default=None, help="Optional path to save the final processing report as JSON.")
    parser.add_argument("--debug-dir", type=Path, default=None, help="Optional directory to save debug arrays and summaries.")
    parser.add_argument("--debug-png", action="store_true", help="Also render PNG images for base surface, relief, and mask.")
    parser.add_argument(
        "--volume-method",
        type=str,
        default="grid_prism",
        choices=("grid_prism", "tin"),
        help="Volume estimation method.",
    )
    parser.add_argument(
        "--units",
        type=str,
        default="m",
        choices=("mm", "cm", "m"),
        help="Linear units used by the source cloud. Converted meter-based metrics are included in the summary.",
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
            PreprocessingConfig(voxel_size=args.voxel_size),
        )
        suggestions = None
        if args.suggest_manual or args.use_suggested:
            suggestions = suggest_manual_points(
                processed,
                up_axis=args.up_axis,
                ring_radius=args.suggested_ring_radius,
                base_point_count=args.suggested_base_count,
                low_percentile=args.suggested_low_percentile,
            )
        if args.suggest_manual and not args.use_suggested and not args.peak and not args.base_point:
            summary = {
                "source_path": str(processed.metadata.source_path),
                "mode": "suggest_manual",
                "up_axis": args.up_axis.lower(),
                "peak_point_xyz": suggestions.peak_point_xyz.tolist(),
                "base_points_xyz": suggestions.base_points_xyz.tolist(),
            }
            if args.report_path:
                write_report(summary, args.report_path)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.whole_cloud:
            result = segment_full_cloud_object(
                processed,
                FullCloudSegmentationConfig(
                    up_axis=args.up_axis,
                    cell_size=args.cell_size,
                    base_height_percentile=args.base_height_percentile,
                ),
            )
        elif args.peak or args.base_point or args.use_suggested:
            if not args.peak or not args.base_point:
                if not args.use_suggested:
                    raise ValueError("Manual mode requires both --peak and at least one --base-point.")
            result = segment_stockpile_manual(
                processed,
                ManualStockpileConfig(
                    up_axis=args.up_axis,
                    cell_size=args.cell_size,
                    point_height_threshold=0.0 if args.point_height_threshold is None else args.point_height_threshold,
                    peak_point_xyz=(
                        suggestions.peak_point_xyz
                        if args.use_suggested
                        else parse_xyz_triplet(args.peak)
                    ),
                    base_points_xyz=(
                        suggestions.base_points_xyz
                        if args.use_suggested
                        else np.vstack([parse_xyz_triplet(item) for item in args.base_point])
                    ),
                ),
            )
        else:
            result = segment_stockpile(
                processed,
                StockpileSegmentationConfig(
                    up_axis=args.up_axis,
                    cell_size=args.cell_size,
                    height_threshold=args.height_threshold,
                    point_height_threshold=args.point_height_threshold,
                    min_region_cells=args.min_region_cells,
                    edge_band_cells=args.edge_band_cells,
                    edge_percentile=args.edge_percentile,
                    max_radius=args.max_radius,
                    ray_count=args.ray_count,
                    boundary_relief_ratio=args.boundary_relief_ratio,
                    boundary_min_relief=args.boundary_min_relief,
                    radial_smoothing_window=args.radial_smoothing_window,
                    boundary_expand_factor=args.boundary_expand_factor,
                ),
            )
        segmented_cloud = subset_cloud(processed, result.point_mask)
        output_path = save_point_cloud(segmented_cloud, args.output) if args.output else None
        debug_artifacts = (
            export_debug_artifacts(result, args.debug_dir, render_png=args.debug_png)
            if args.debug_dir
            else None
        )
        volume_result = estimate_stockpile_volume(result, processed, method=args.volume_method)
        geometry_result = estimate_stockpile_geometry(processed, result)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.whole_cloud:
        mode = "whole_cloud"
    else:
        mode = "manual" if (args.peak or args.use_suggested) else "automatic"
    summary = build_run_summary(
        args=args,
        processed=processed,
        result=result,
        volume_result=volume_result,
        geometry_result=geometry_result,
        output_path=output_path,
        debug_artifacts=debug_artifacts,
        mode=mode,
        suggestions=suggestions,
    )
    if args.report_path:
        write_report(summary, args.report_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def parse_xyz_triplet(raw: str) -> "np.ndarray":
    parts = [item.strip() for item in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected point in format x,y,z, got: {raw}")
    try:
        return np.asarray([float(part) for part in parts], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Failed to parse point coordinates: {raw}") from exc


def build_run_summary(
    *,
    args: argparse.Namespace,
    processed,
    result,
    volume_result,
    geometry_result,
    output_path: Path | None,
    debug_artifacts,
    mode: str,
    suggestions,
) -> dict:
    summary = {
        "report_version": 1,
        "source_path": str(processed.metadata.source_path),
        "source_format": processed.metadata.source_format,
        "source_point_count": processed.metadata.point_count,
        "source_units": args.units.lower(),
        "mode": mode,
        "up_axis": args.up_axis.lower(),
        "paths": {
            "segmented_cloud": str(output_path) if output_path else None,
            "debug_dir": str(debug_artifacts.debug_dir) if debug_artifacts else None,
        },
        "parameters": {
            "voxel_size": args.voxel_size,
            "outlier_mean_k": args.outlier_mean_k,
            "outlier_multiplier": args.outlier_multiplier,
            "cell_size": result.cell_size,
            "cell_size_m": float(convert_length_values([result.cell_size], args.units)[0]),
            "point_height_threshold": args.point_height_threshold,
            "volume_method": args.volume_method,
            "whole_cloud": bool(getattr(args, "whole_cloud", False)),
        },
        "segmentation": {
            "segmented_point_count": result.selected_point_count,
            "selected_cell_count": result.selected_cell_count,
            "seed_cell": list(result.seed_cell),
            "grid_origin_xy": result.grid_min_xy.tolist(),
            "grid_origin_xy_m": convert_length_values(result.grid_min_xy, args.units).tolist(),
        },
        "metrics": {
            "peak_height": result.peak_height,
            "peak_height_m": float(convert_length_values([result.peak_height], args.units)[0]),
            "volume": volume_result.volume,
            "volume_m3": convert_volume_value(volume_result.volume, args.units),
            "footprint_area": volume_result.footprint_area,
            "footprint_area_m2": convert_area_value(volume_result.footprint_area, args.units),
            "polygon_area": volume_result.polygon_area,
            "polygon_area_m2": convert_area_value(volume_result.polygon_area, args.units),
            "cell_area": volume_result.cell_area,
            "cell_area_m2": convert_area_value(volume_result.cell_area, args.units),
            "mean_height": volume_result.mean_height,
            "mean_height_m": float(convert_length_values([volume_result.mean_height], args.units)[0]),
            "max_height": volume_result.max_height,
            "max_height_m": float(convert_length_values([volume_result.max_height], args.units)[0]),
            "volume_cell_count": volume_result.contributing_cell_count,
            "volume_point_count": volume_result.contributing_point_count,
            "triangle_count": volume_result.triangle_count,
        },
        "geometry": {
            "point_count": geometry_result.point_count,
            "length": geometry_result.length,
            "length_m": float(convert_length_values([geometry_result.length], args.units)[0]),
            "width": geometry_result.width,
            "width_m": float(convert_length_values([geometry_result.width], args.units)[0]),
            "height": geometry_result.height,
            "height_m": float(convert_length_values([geometry_result.height], args.units)[0]),
            "bbox_span_x": geometry_result.bbox_span_x,
            "bbox_span_x_m": float(convert_length_values([geometry_result.bbox_span_x], args.units)[0]),
            "bbox_span_y": geometry_result.bbox_span_y,
            "bbox_span_y_m": float(convert_length_values([geometry_result.bbox_span_y], args.units)[0]),
            "principal_length": geometry_result.principal_length,
            "principal_length_m": float(convert_length_values([geometry_result.principal_length], args.units)[0]),
            "principal_width": geometry_result.principal_width,
            "principal_width_m": float(convert_length_values([geometry_result.principal_width], args.units)[0]),
            "principal_azimuth_deg": geometry_result.principal_azimuth_deg,
            "surface_area": geometry_result.surface_area,
            "surface_area_m2": convert_area_value(geometry_result.surface_area, args.units),
            "projected_area": geometry_result.projected_area,
            "projected_area_m2": convert_area_value(geometry_result.projected_area, args.units),
            "surface_triangle_count": geometry_result.triangle_count,
            "mean_slope_deg": geometry_result.mean_slope_deg,
            "max_slope_deg": geometry_result.max_slope_deg,
            "mean_normal_xyz": geometry_result.mean_normal_xyz.tolist(),
            "normal_sample_count": geometry_result.normal_sample_count,
            "mean_curvature": geometry_result.mean_curvature,
            "max_curvature": geometry_result.max_curvature,
            "mean_roughness": geometry_result.mean_roughness,
            "mean_roughness_m": float(convert_length_values([geometry_result.mean_roughness], args.units)[0]),
            "max_roughness": geometry_result.max_roughness,
            "max_roughness_m": float(convert_length_values([geometry_result.max_roughness], args.units)[0]),
        },
    }

    if mode == "automatic":
        summary["parameters"].update(
            {
                "height_threshold": args.height_threshold,
                "min_region_cells": args.min_region_cells,
                "edge_band_cells": args.edge_band_cells,
                "edge_percentile": args.edge_percentile,
                "max_radius": args.max_radius,
                "ray_count": args.ray_count,
                "boundary_relief_ratio": args.boundary_relief_ratio,
                "boundary_min_relief": args.boundary_min_relief,
                "radial_smoothing_window": args.radial_smoothing_window,
                "boundary_expand_factor": args.boundary_expand_factor,
            }
        )
    elif mode == "manual":
        summary["parameters"].update(
            {
                "peak": args.peak,
                "base_point_count": len(args.base_point) if args.base_point else 0,
                "use_suggested": bool(args.use_suggested),
                "suggested_ring_radius": args.suggested_ring_radius,
                "suggested_base_count": args.suggested_base_count,
                "suggested_low_percentile": args.suggested_low_percentile,
            }
        )
    else:
        summary["parameters"].update(
            {
                "base_height_percentile": args.base_height_percentile,
            }
        )

    if suggestions is not None:
        summary["suggestions"] = {
            "peak_point_xyz": suggestions.peak_point_xyz.tolist(),
            "base_points_xyz": suggestions.base_points_xyz.tolist(),
        }

    return summary


def write_report(summary: dict, report_path: Path) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report_path


if __name__ == "__main__":
    raise SystemExit(main())
