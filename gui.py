from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PySide6 import QtCore, QtWidgets

try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
except Exception:  # pragma: no cover - runtime environment dependent
    pv = None
    QtInteractor = None

try:
    import open3d as o3d
except Exception:  # pragma: no cover - runtime environment dependent
    o3d = None

from .geometry import build_stockpile_tin_surface, estimate_stockpile_geometry
from .io import build_statistical_outlier_filter, load_point_cloud, save_point_cloud
from .models import PointCloudData, PreprocessingConfig
from .preprocess import preprocess_point_cloud
from .stockpile import (
    FullCloudSegmentationConfig,
    ManualStockpileConfig,
    StockpileSegmentationConfig,
    segment_full_cloud_object,
    segment_stockpile,
    segment_stockpile_manual,
    subset_cloud,
    suggest_manual_points,
)
from .stockpile_cli import build_run_summary, write_report
from .units import linear_unit_scale_to_meters
from .volume import estimate_stockpile_volume


@dataclass(slots=True)
class GuiParameterSuggestion:
    voxel_size: float | None
    outlier_mean_k: int | None
    outlier_multiplier: float | None
    cell_size: float
    point_height_threshold: float
    suggested_ring_radius: float
    suggested_base_count: int
    suggested_low_percentile: float
    height_threshold: float
    min_region_cells: int
    ray_count: int
    boundary_min_relief: float
    boundary_expand_factor: float
    max_radius: float


class StockpileGuiWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PC Geometry GUI")
        self.resize(1500, 900)

        self._loaded_cloud: PointCloudData | None = None
        self._processed_cloud: PointCloudData | None = None
        self._segmented_cloud: PointCloudData | None = None
        self._last_summary: dict | None = None
        self._last_segmented_path: Path | None = None
        self._last_report_path: Path | None = None
        self._height_overlay: tuple[np.ndarray, np.ndarray] | None = None
        self._base_surface_overlay: np.ndarray | None = None
        self._tin_surface_overlay: tuple[np.ndarray, np.ndarray] | None = None
        self._viewer_mode = "embedded" if (pv is not None and QtInteractor is not None) else "external"

        self._build_ui()
        self._update_mode_fields()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        controls = QtWidgets.QWidget()
        controls.setMaximumWidth(420)
        controls_layout = QtWidgets.QVBoxLayout(controls)
        controls_layout.setContentsMargins(8, 8, 8, 8)
        controls_layout.setSpacing(8)
        layout.addWidget(controls, 0)

        viewer_container = QtWidgets.QWidget()
        viewer_layout = QtWidgets.QVBoxLayout(viewer_container)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(viewer_container, 1)

        self.plotter = None
        if self._viewer_mode == "embedded":
            self.plotter = QtInteractor(viewer_container)
            viewer_layout.addWidget(self.plotter.interactor)
            self.plotter.set_background("#0B4F71")
        else:
            fallback = QtWidgets.QLabel(
                "Embedded 3D viewer is unavailable in the current environment.\n"
                "The GUI will open point clouds in an external Open3D window."
            )
            fallback.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            fallback.setStyleSheet("background-color: #0B4F71; color: #E8EEF2; font-size: 16px;")
            viewer_layout.addWidget(fallback)

        tabs = QtWidgets.QTabWidget()
        controls_layout.addWidget(tabs, 1)

        input_tab = QtWidgets.QWidget()
        input_layout = QtWidgets.QVBoxLayout(input_tab)
        input_layout.setContentsMargins(6, 6, 6, 6)
        input_layout.setSpacing(8)
        tabs.addTab(input_tab, "Input")

        results_tab = QtWidgets.QWidget()
        results_layout = QtWidgets.QVBoxLayout(results_tab)
        results_layout.setContentsMargins(6, 6, 6, 6)
        results_layout.setSpacing(8)
        tabs.addTab(results_tab, "Results")

        file_group = QtWidgets.QGroupBox("Input")
        file_layout = QtWidgets.QGridLayout(file_group)
        self.path_edit = QtWidgets.QLineEdit()
        browse_button = QtWidgets.QPushButton("Browse")
        browse_button.clicked.connect(self._browse_file)
        file_layout.addWidget(QtWidgets.QLabel("Point Cloud"), 0, 0)
        file_layout.addWidget(self.path_edit, 0, 1)
        file_layout.addWidget(browse_button, 0, 2)

        self.units_combo = QtWidgets.QComboBox()
        self.units_combo.addItems(["m", "cm", "mm"])
        self.up_axis_combo = QtWidgets.QComboBox()
        self.up_axis_combo.addItems(["z", "y", "x"])
        file_layout.addWidget(QtWidgets.QLabel("Units"), 1, 0)
        file_layout.addWidget(self.units_combo, 1, 1)
        file_layout.addWidget(QtWidgets.QLabel("Up Axis"), 2, 0)
        file_layout.addWidget(self.up_axis_combo, 2, 1)
        input_layout.addWidget(file_group)

        preprocess_group = QtWidgets.QGroupBox("Preprocess")
        preprocess_layout = QtWidgets.QGridLayout(preprocess_group)
        self.voxel_size_spin = self._double_spin(0.0, 10.0, 0.0, decimals=3, step=0.05)
        self.outlier_mean_k_spin = self._int_spin(0, 200, 0)
        self.outlier_multiplier_spin = self._double_spin(0.0, 10.0, 0.0, decimals=3, step=0.1)
        preprocess_layout.addWidget(QtWidgets.QLabel("Voxel Size"), 0, 0)
        preprocess_layout.addWidget(self.voxel_size_spin, 0, 1)
        preprocess_layout.addWidget(QtWidgets.QLabel("Outlier Mean K"), 1, 0)
        preprocess_layout.addWidget(self.outlier_mean_k_spin, 1, 1)
        preprocess_layout.addWidget(QtWidgets.QLabel("Outlier Multiplier"), 2, 0)
        preprocess_layout.addWidget(self.outlier_multiplier_spin, 2, 1)
        input_layout.addWidget(preprocess_group)

        mode_group = QtWidgets.QGroupBox("Segmentation")
        mode_layout = QtWidgets.QVBoxLayout(mode_group)
        mode_form = QtWidgets.QGridLayout()
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Whole Cloud", "whole_cloud")
        self.mode_combo.addItem("Hybrid Suggested", "hybrid")
        self.mode_combo.addItem("Automatic", "automatic")
        self.mode_combo.currentIndexChanged.connect(self._update_mode_fields)
        self.volume_method_combo = QtWidgets.QComboBox()
        self.volume_method_combo.addItems(["tin", "grid_prism"])
        self.cell_size_spin = self._double_spin(0.01, 10.0, 0.15, decimals=3, step=0.05)
        self.point_height_spin = self._double_spin(0.0, 10.0, 0.05, decimals=3, step=0.05)
        mode_form.addWidget(QtWidgets.QLabel("Mode"), 0, 0)
        mode_form.addWidget(self.mode_combo, 0, 1)
        mode_form.addWidget(QtWidgets.QLabel("Volume"), 1, 0)
        mode_form.addWidget(self.volume_method_combo, 1, 1)
        mode_form.addWidget(QtWidgets.QLabel("Cell Size"), 2, 0)
        mode_form.addWidget(self.cell_size_spin, 2, 1)
        mode_form.addWidget(QtWidgets.QLabel("Point Height"), 3, 0)
        mode_form.addWidget(self.point_height_spin, 3, 1)
        mode_layout.addLayout(mode_form)

        self.hybrid_group = QtWidgets.QGroupBox("Hybrid Suggested Settings")
        hybrid_layout = QtWidgets.QGridLayout(self.hybrid_group)
        self.suggested_ring_radius_spin = self._double_spin(0.0, 50.0, 2.6, decimals=3, step=0.1)
        self.suggested_base_count_spin = self._int_spin(3, 64, 12)
        self.suggested_low_percentile_spin = self._double_spin(0.0, 100.0, 35.0, decimals=1, step=1.0)
        hybrid_layout.addWidget(QtWidgets.QLabel("Ring Radius"), 0, 0)
        hybrid_layout.addWidget(self.suggested_ring_radius_spin, 0, 1)
        hybrid_layout.addWidget(QtWidgets.QLabel("Base Count"), 1, 0)
        hybrid_layout.addWidget(self.suggested_base_count_spin, 1, 1)
        hybrid_layout.addWidget(QtWidgets.QLabel("Low Percentile"), 2, 0)
        hybrid_layout.addWidget(self.suggested_low_percentile_spin, 2, 1)
        mode_layout.addWidget(self.hybrid_group)

        self.automatic_group = QtWidgets.QGroupBox("Automatic Settings")
        automatic_layout = QtWidgets.QGridLayout(self.automatic_group)
        self.height_threshold_spin = self._double_spin(0.0, 10.0, 0.08, decimals=3, step=0.05)
        self.min_region_cells_spin = self._int_spin(1, 10000, 6)
        self.ray_count_spin = self._int_spin(8, 360, 48)
        self.boundary_min_relief_spin = self._double_spin(0.0, 10.0, 0.12, decimals=3, step=0.05)
        self.boundary_expand_spin = self._double_spin(0.1, 10.0, 0.8, decimals=3, step=0.05)
        self.max_radius_spin = self._double_spin(0.0, 100.0, 3.5, decimals=3, step=0.1)
        automatic_layout.addWidget(QtWidgets.QLabel("Height Threshold"), 0, 0)
        automatic_layout.addWidget(self.height_threshold_spin, 0, 1)
        automatic_layout.addWidget(QtWidgets.QLabel("Min Region Cells"), 1, 0)
        automatic_layout.addWidget(self.min_region_cells_spin, 1, 1)
        automatic_layout.addWidget(QtWidgets.QLabel("Ray Count"), 2, 0)
        automatic_layout.addWidget(self.ray_count_spin, 2, 1)
        automatic_layout.addWidget(QtWidgets.QLabel("Boundary Min Relief"), 3, 0)
        automatic_layout.addWidget(self.boundary_min_relief_spin, 3, 1)
        automatic_layout.addWidget(QtWidgets.QLabel("Boundary Expand"), 4, 0)
        automatic_layout.addWidget(self.boundary_expand_spin, 4, 1)
        automatic_layout.addWidget(QtWidgets.QLabel("Max Radius"), 5, 0)
        automatic_layout.addWidget(self.max_radius_spin, 5, 1)
        mode_layout.addWidget(self.automatic_group)
        input_layout.addWidget(mode_group)

        buttons_layout = QtWidgets.QGridLayout()
        load_button = QtWidgets.QPushButton("Load && Show")
        load_button.clicked.connect(self._load_and_show_cloud)
        suggest_button = QtWidgets.QPushButton("Reload Suggestions")
        suggest_button.clicked.connect(self._reload_suggestions)
        segment_button = QtWidgets.QPushButton("Run Segmentation")
        segment_button.clicked.connect(self._run_segmentation)
        original_button = QtWidgets.QPushButton("Show Original")
        original_button.clicked.connect(self._show_original_cloud)
        segmented_button = QtWidgets.QPushButton("Show Segmented")
        segmented_button.clicked.connect(self._show_segmented_cloud)
        self.save_segment_button = QtWidgets.QPushButton("Save Segmented Cloud As...")
        self.save_segment_button.clicked.connect(self._save_segmented_as)
        self.save_segment_button.setEnabled(False)
        self.save_report_button = QtWidgets.QPushButton("Save Report As...")
        self.save_report_button.clicked.connect(self._save_report_as)
        self.save_report_button.setEnabled(False)
        self.open_output_button = QtWidgets.QPushButton("Open Output Folder")
        self.open_output_button.clicked.connect(self._open_output_folder)
        self.open_output_button.setEnabled(False)
        buttons_layout.addWidget(load_button, 0, 0)
        buttons_layout.addWidget(suggest_button, 0, 1)
        buttons_layout.addWidget(segment_button, 1, 0)
        buttons_layout.addWidget(original_button, 1, 1)
        buttons_layout.addWidget(segmented_button, 2, 0)
        buttons_layout.addWidget(self.open_output_button, 2, 1)
        buttons_layout.addWidget(self.save_segment_button, 3, 0)
        buttons_layout.addWidget(self.save_report_button, 3, 1)
        input_layout.addLayout(buttons_layout)

        display_group = QtWidgets.QGroupBox("Display")
        display_layout = QtWidgets.QGridLayout(display_group)
        self.show_original_check = QtWidgets.QCheckBox("Original Cloud")
        self.show_original_check.setChecked(True)
        self.show_original_check.toggled.connect(self._refresh_scene)
        self.show_segmented_check = QtWidgets.QCheckBox("Segmented Cloud")
        self.show_segmented_check.setChecked(True)
        self.show_segmented_check.toggled.connect(self._refresh_scene)
        self.show_base_surface_check = QtWidgets.QCheckBox("Base Surface")
        self.show_base_surface_check.setChecked(True)
        self.show_base_surface_check.toggled.connect(self._refresh_scene)
        self.show_tin_surface_check = QtWidgets.QCheckBox("TIN Surface")
        self.show_tin_surface_check.setChecked(False)
        self.show_tin_surface_check.toggled.connect(self._refresh_scene)
        self.show_height_check = QtWidgets.QCheckBox("Height Line")
        self.show_height_check.setChecked(True)
        self.show_height_check.toggled.connect(self._refresh_scene)
        display_layout.addWidget(self.show_original_check, 0, 0)
        display_layout.addWidget(self.show_segmented_check, 0, 1)
        display_layout.addWidget(self.show_base_surface_check, 1, 0)
        display_layout.addWidget(self.show_tin_surface_check, 1, 1)
        display_layout.addWidget(self.show_height_check, 2, 0)
        input_layout.addWidget(display_group)

        self.summary_text = QtWidgets.QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        results_layout.addWidget(self.summary_text, 1)

    def _double_spin(self, minimum: float, maximum: float, value: float, *, decimals: int, step: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        return spin

    def _int_spin(self, minimum: int, maximum: int, value: int) -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    def _browse_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Point Cloud",
            str(Path.cwd()),
            "Point Clouds (*.laz *.las *.ply *.pcd *.xyz);;All Files (*.*)",
        )
        if path:
            self.path_edit.setText(path)

    def _update_mode_fields(self) -> None:
        mode = self.mode_combo.currentData()
        self.hybrid_group.setVisible(mode == "hybrid")
        self.automatic_group.setVisible(mode == "automatic")

    def _load_and_show_cloud(self) -> None:
        try:
            cloud = self._load_processed_cloud()
            self._processed_cloud = cloud
            self._segmented_cloud = None
            self._last_summary = None
            self._last_segmented_path = None
            self._last_report_path = None
            self._height_overlay = None
            self._base_surface_overlay = None
            self._tin_surface_overlay = None
            self.save_segment_button.setEnabled(False)
            self.save_report_button.setEnabled(False)
            self.open_output_button.setEnabled(False)
            suggestion = suggest_gui_parameters(cloud)
            self._apply_parameter_suggestion(suggestion)
            self._refresh_scene()
            self.summary_text.setPlainText(
                self._format_load_summary(
                    cloud=cloud,
                    suggestion=suggestion,
                )
            )
        except Exception as exc:
            self._show_error(exc)

    def _reload_suggestions(self) -> None:
        try:
            cloud = self._processed_cloud or self._load_processed_cloud()
            suggestion = suggest_gui_parameters(cloud)
            self._apply_parameter_suggestion(suggestion)
            self.summary_text.setPlainText(
                self._format_load_summary(
                    cloud=cloud,
                    suggestion=suggestion,
                )
            )
        except Exception as exc:
            self._show_error(exc)

    def _show_original_cloud(self) -> None:
        if self._processed_cloud is None:
            self._load_and_show_cloud()
            return
        self.show_original_check.setChecked(True)
        self._refresh_scene()

    def _show_segmented_cloud(self) -> None:
        if self._segmented_cloud is None:
            QtWidgets.QMessageBox.information(self, "Segmented Cloud", "Run segmentation first.")
            return
        self.show_segmented_check.setChecked(True)
        self._refresh_scene()

    def _run_segmentation(self) -> None:
        try:
            processed = self._processed_cloud or self._load_processed_cloud()
            self._processed_cloud = processed
            result, suggestions, mode = self._segment_cloud(processed)
            segmented_cloud = subset_cloud(processed, result.point_mask)
            self._segmented_cloud = segmented_cloud
            self._height_overlay = self._build_height_overlay(processed, result)
            self._base_surface_overlay = self._build_base_surface_overlay(result)
            self._tin_surface_overlay = self._build_tin_surface_overlay(processed, result)

            input_path = Path(self.path_edit.text().strip())
            output_path, report_path = build_default_output_paths(input_path)
            saved_segment = save_point_cloud(segmented_cloud, output_path)
            volume_result = estimate_stockpile_volume(
                result,
                processed,
                method=self.volume_method_combo.currentText(),
            )
            geometry_result = estimate_stockpile_geometry(processed, result)

            # lightweight namespace replacement for summary builder
            class _Args:
                pass
            arg_ns = _Args()
            arg_ns.units = self.units_combo.currentText()
            arg_ns.up_axis = self.up_axis_combo.currentText()
            arg_ns.whole_cloud = mode == "whole_cloud"
            arg_ns.base_height_percentile = 0.0
            arg_ns.voxel_size = self._optional_float(self.voxel_size_spin)
            arg_ns.outlier_mean_k = self._optional_int(self.outlier_mean_k_spin)
            arg_ns.outlier_multiplier = self._optional_float(self.outlier_multiplier_spin)
            arg_ns.point_height_threshold = self._optional_float(self.point_height_spin)
            arg_ns.volume_method = self.volume_method_combo.currentText()
            arg_ns.height_threshold = self._optional_float(self.height_threshold_spin)
            arg_ns.min_region_cells = self.min_region_cells_spin.value()
            arg_ns.edge_band_cells = 2
            arg_ns.edge_percentile = 10.0
            arg_ns.max_radius = self._optional_float(self.max_radius_spin)
            arg_ns.ray_count = self.ray_count_spin.value()
            arg_ns.boundary_relief_ratio = 0.22
            arg_ns.boundary_min_relief = self._optional_float(self.boundary_min_relief_spin)
            arg_ns.radial_smoothing_window = 5
            arg_ns.boundary_expand_factor = self.boundary_expand_spin.value()
            arg_ns.peak = None
            arg_ns.base_point = None
            arg_ns.use_suggested = mode == "manual"
            arg_ns.suggested_ring_radius = self._optional_float(self.suggested_ring_radius_spin)
            arg_ns.suggested_base_count = self.suggested_base_count_spin.value()
            arg_ns.suggested_low_percentile = self.suggested_low_percentile_spin.value()

            summary = build_run_summary(
                args=arg_ns,
                processed=processed,
                result=result,
                volume_result=volume_result,
                geometry_result=geometry_result,
                output_path=saved_segment,
                debug_artifacts=None,
                mode=mode,
                suggestions=suggestions,
            )
            write_report(summary, report_path)
            self._last_summary = summary
            self._last_segmented_path = saved_segment
            self._last_report_path = report_path
            self.save_segment_button.setEnabled(True)
            self.save_report_button.setEnabled(True)
            self.open_output_button.setEnabled(True)
            self.summary_text.setPlainText(self._format_result_summary(summary))
            self._refresh_scene(reset=True)
        except Exception as exc:
            self._show_error(exc)

    def _refresh_scene(self, checked: bool | None = None, *, reset: bool = False) -> None:
        del checked
        if self.plotter is None:
            return

        for actor_name in (
            "original",
            "segmented",
            "base_surface",
            "tin_surface",
            "height_line",
            "height_points",
            "height_label",
        ):
            self.plotter.remove_actor(actor_name, render=False)

        if self.show_original_check.isChecked() and self._processed_cloud is not None:
            opacity = 0.18 if self._segmented_cloud is not None and self.show_segmented_check.isChecked() else 1.0
            self._render_cloud(self._processed_cloud.xyz, color="#9FB3C8" if opacity < 1.0 else "#E8EEF2", name="original", opacity=opacity, reset=False, render=False)

        if self.show_segmented_check.isChecked() and self._segmented_cloud is not None:
            self._render_cloud(self._segmented_cloud.xyz, color="#F28E2B", name="segmented", opacity=1.0, reset=False, render=False)

        if self.show_base_surface_check.isChecked():
            self._render_base_surface_overlay(render=False)

        if self.show_tin_surface_check.isChecked():
            self._render_tin_surface_overlay(render=False)

        if self.show_height_check.isChecked():
            self._render_height_overlay(render=False)

        if reset:
            self.plotter.reset_camera()
        self.plotter.render()

    def _save_report_as(self) -> None:
        if self._last_summary is None:
            QtWidgets.QMessageBox.information(self, "Save Report", "Run segmentation first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Report",
            str(Path.cwd() / "stockpile_report.json"),
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            write_report(self._last_summary, Path(path))
        except Exception as exc:
            self._show_error(exc)

    def _save_segmented_as(self) -> None:
        if self._segmented_cloud is None:
            QtWidgets.QMessageBox.information(self, "Save Segmented Cloud", "Run segmentation first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Segmented Cloud",
            str(self._last_segmented_path or (Path.cwd() / "segmented.xyz")),
            "XYZ Files (*.xyz);;PLY Files (*.ply);;LAS Files (*.las);;All Files (*.*)",
        )
        if not path:
            return
        try:
            save_point_cloud(self._segmented_cloud, Path(path))
        except Exception as exc:
            self._show_error(exc)

    def _open_output_folder(self) -> None:
        target = self._last_report_path or self._last_segmented_path
        if target is None:
            QtWidgets.QMessageBox.information(self, "Open Output Folder", "No output folder is available yet.")
            return
        folder = target.parent
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            self._show_error(exc)

    def _load_processed_cloud(self) -> PointCloudData:
        path_text = self.path_edit.text().strip()
        if not path_text:
            raise ValueError("Select a point cloud file first.")

        path = Path(path_text)
        filters = build_statistical_outlier_filter(
            self._optional_int(self.outlier_mean_k_spin),
            self._optional_float(self.outlier_multiplier_spin),
        )
        cloud = load_point_cloud(path, pdal_filters=filters)
        processed = preprocess_point_cloud(
            cloud,
            PreprocessingConfig(
                voxel_size=self._optional_float(self.voxel_size_spin),
            ),
        )
        self._loaded_cloud = cloud
        return processed

    def _segment_cloud(self, processed: PointCloudData):
        mode = self.mode_combo.currentData()
        if mode == "whole_cloud":
            result = segment_full_cloud_object(
                processed,
                FullCloudSegmentationConfig(
                    up_axis=self.up_axis_combo.currentText(),
                    cell_size=self.cell_size_spin.value(),
                    base_height_percentile=0.0,
                ),
            )
            return result, None, "whole_cloud"

        if mode == "hybrid":
            suggestions = suggest_manual_points(
                processed,
                up_axis=self.up_axis_combo.currentText(),
                ring_radius=self._optional_float(self.suggested_ring_radius_spin),
                base_point_count=self.suggested_base_count_spin.value(),
                low_percentile=self.suggested_low_percentile_spin.value(),
            )
            result = segment_stockpile_manual(
                processed,
                ManualStockpileConfig(
                    up_axis=self.up_axis_combo.currentText(),
                    cell_size=self.cell_size_spin.value(),
                    point_height_threshold=self._optional_float(self.point_height_spin) or 0.0,
                    peak_point_xyz=suggestions.peak_point_xyz,
                    base_points_xyz=suggestions.base_points_xyz,
                ),
            )
            return result, suggestions, "manual"

        result = segment_stockpile(
            processed,
            StockpileSegmentationConfig(
                up_axis=self.up_axis_combo.currentText(),
                cell_size=self.cell_size_spin.value(),
                height_threshold=self._optional_float(self.height_threshold_spin) or 0.0,
                point_height_threshold=self._optional_float(self.point_height_spin),
                min_region_cells=self.min_region_cells_spin.value(),
                edge_band_cells=2,
                edge_percentile=10.0,
                max_radius=self._optional_float(self.max_radius_spin),
                ray_count=self.ray_count_spin.value(),
                boundary_relief_ratio=0.22,
                boundary_min_relief=self._optional_float(self.boundary_min_relief_spin),
                radial_smoothing_window=5,
                boundary_expand_factor=self.boundary_expand_spin.value(),
            ),
        )
        return result, None, "automatic"

    def _render_cloud(
        self,
        xyz: np.ndarray,
        *,
        color: str,
        name: str,
        opacity: float = 1.0,
        reset: bool = True,
        render: bool = True,
    ) -> None:
        points = np.asarray(xyz, dtype=np.float32)
        if self.plotter is not None and pv is not None:
            self.plotter.remove_actor(name, render=False)
            poly = pv.PolyData(points)
            self.plotter.add_points(
                poly,
                name=name,
                color=color,
                render_points_as_spheres=True,
                point_size=6,
                opacity=opacity,
            )
            if reset:
                self.plotter.reset_camera()
            if render:
                self.plotter.render()
            return

        if o3d is None:
            raise RuntimeError("No available 3D viewer backend. Install pyvistaqt or open3d.")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        rgb = _hex_to_rgb(color)
        colors = np.tile(rgb, (len(points), 1))
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.visualization.draw_geometries([pcd], window_name=f"PC Geometry - {name}")

    def _build_height_overlay(
        self,
        cloud: PointCloudData,
        result,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        segmented_xyz = cloud.xyz[result.point_mask]
        if segmented_xyz.size == 0:
            return None

        vertical_axis = int(result.vertical_axis)
        horizontal_axes = tuple(int(axis) for axis in result.horizontal_axes)
        peak_index = int(np.argmax(segmented_xyz[:, vertical_axis]))
        peak_point = segmented_xyz[peak_index].astype(np.float64, copy=True)

        peak_xy = peak_point[list(horizontal_axes)]
        cell_x = int(np.floor((peak_xy[0] - result.grid_min_xy[0]) / result.cell_size))
        cell_y = int(np.floor((peak_xy[1] - result.grid_min_xy[1]) / result.cell_size))
        rows, cols = result.base_surface.shape
        if cell_x < 0 or cell_x >= cols or cell_y < 0 or cell_y >= rows:
            return None

        base_z = float(result.base_surface[cell_y, cell_x])
        if not np.isfinite(base_z):
            return None

        base_point = peak_point.copy()
        base_point[vertical_axis] = base_z
        return peak_point, base_point

    def _build_base_surface_overlay(self, result) -> np.ndarray | None:
        valid_mask = result.cell_mask & np.isfinite(result.base_surface)
        if not np.any(valid_mask):
            return None

        rows, cols = result.base_surface.shape
        yy, xx = np.nonzero(valid_mask)
        horizontal_axes = tuple(int(axis) for axis in result.horizontal_axes)
        vertical_axis = int(result.vertical_axis)

        points = np.zeros((len(xx), 3), dtype=np.float64)
        points[:, horizontal_axes[0]] = result.grid_min_xy[0] + (xx + 0.5) * result.cell_size
        points[:, horizontal_axes[1]] = result.grid_min_xy[1] + (yy + 0.5) * result.cell_size
        points[:, vertical_axis] = result.base_surface[yy, xx]
        return points

    def _build_tin_surface_overlay(
        self,
        cloud: PointCloudData,
        result,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            return build_stockpile_tin_surface(cloud, result)
        except Exception:
            return None

    def _render_base_surface_overlay(self, *, render: bool = True) -> None:
        if self.plotter is None or pv is None:
            return

        self.plotter.remove_actor("base_surface", render=False)
        if self._base_surface_overlay is None or len(self._base_surface_overlay) < 3:
            if render:
                self.plotter.render()
            return

        surface_points = pv.PolyData(self._base_surface_overlay)
        surface_mesh = surface_points.delaunay_2d()
        self.plotter.add_mesh(
            surface_mesh,
            name="base_surface",
            color="#76B7B2",
            opacity=0.35,
            show_edges=True,
            edge_color="#CFE8E6",
            line_width=1,
        )
        if render:
            self.plotter.render()

    def _render_tin_surface_overlay(self, *, render: bool = True) -> None:
        if self.plotter is None or pv is None:
            return

        self.plotter.remove_actor("tin_surface", render=False)
        if self._tin_surface_overlay is None:
            if render:
                self.plotter.render()
            return

        surface_points, triangles = self._tin_surface_overlay
        if len(surface_points) < 3 or len(triangles) == 0:
            if render:
                self.plotter.render()
            return

        faces = np.hstack(
            [
                np.full((len(triangles), 1), 3, dtype=np.int32),
                triangles.astype(np.int32, copy=False),
            ]
        ).ravel()
        surface_mesh = pv.PolyData(surface_points, faces)
        self.plotter.add_mesh(
            surface_mesh,
            name="tin_surface",
            color="#F3A65A",
            opacity=0.45,
            show_edges=True,
            edge_color="#FFD8A8",
            line_width=1,
        )
        if render:
            self.plotter.render()

    def _render_height_overlay(self, *, render: bool = True) -> None:
        if self.plotter is None or pv is None:
            return

        self.plotter.remove_actor("height_line", render=False)
        self.plotter.remove_actor("height_points", render=False)
        self.plotter.remove_actor("height_label", render=False)

        if self._height_overlay is None:
            if render:
                self.plotter.render()
            return

        top_point, base_point = self._height_overlay
        height_value = float(np.linalg.norm(top_point - base_point))
        units = self._last_summary["source_units"] if self._last_summary is not None else self.units_combo.currentText()
        label_point = (top_point + base_point) / 2.0
        vertical_axis = int(np.argmax(np.abs(top_point - base_point)))
        label_point[vertical_axis] += max(height_value * 0.04, 0.02)
        line = pv.Line(top_point, base_point)
        markers = pv.PolyData(np.vstack([top_point, base_point]))
        self.plotter.add_mesh(line, name="height_line", color="#E15759", line_width=5)
        self.plotter.add_points(
            markers,
            name="height_points",
            color="#E15759",
            render_points_as_spheres=True,
            point_size=14,
        )
        self.plotter.add_point_labels(
            np.asarray([label_point]),
            [f"{height_value:.3f} {units}"],
            name="height_label",
            text_color="white",
            shape_color="#1F2A30",
            shape_opacity=0.75,
            font_size=14,
            margin=8,
            always_visible=True,
            point_size=0,
            render_points_as_spheres=False,
        )
        if render:
            self.plotter.render()

    def _optional_float(self, spin: QtWidgets.QDoubleSpinBox) -> float | None:
        value = spin.value()
        return None if abs(value) < 1e-12 else float(value)

    def _optional_int(self, spin: QtWidgets.QSpinBox) -> int | None:
        value = spin.value()
        return None if value == 0 else int(value)

    def _apply_parameter_suggestion(self, suggestion: GuiParameterSuggestion) -> None:
        self.voxel_size_spin.setValue(0.0 if suggestion.voxel_size is None else suggestion.voxel_size)
        self.outlier_mean_k_spin.setValue(0 if suggestion.outlier_mean_k is None else suggestion.outlier_mean_k)
        self.outlier_multiplier_spin.setValue(0.0 if suggestion.outlier_multiplier is None else suggestion.outlier_multiplier)
        self.cell_size_spin.setValue(suggestion.cell_size)
        self.point_height_spin.setValue(suggestion.point_height_threshold)
        self.suggested_ring_radius_spin.setValue(suggestion.suggested_ring_radius)
        self.suggested_base_count_spin.setValue(suggestion.suggested_base_count)
        self.suggested_low_percentile_spin.setValue(suggestion.suggested_low_percentile)
        self.height_threshold_spin.setValue(suggestion.height_threshold)
        self.min_region_cells_spin.setValue(suggestion.min_region_cells)
        self.ray_count_spin.setValue(suggestion.ray_count)
        self.boundary_min_relief_spin.setValue(suggestion.boundary_min_relief)
        self.boundary_expand_spin.setValue(suggestion.boundary_expand_factor)
        self.max_radius_spin.setValue(suggestion.max_radius)

    def _show_error(self, exc: Exception) -> None:
        QtWidgets.QMessageBox.critical(self, "Error", str(exc))

    def _format_load_summary(
        self,
        *,
        cloud: PointCloudData,
        suggestion: GuiParameterSuggestion,
    ) -> str:
        span = np.asarray(cloud.metadata.bounds.span_xyz, dtype=np.float64)
        units = self.units_combo.currentText()
        return (
            "Cloud Loaded\n\n"
            f"File: {cloud.metadata.source_path.name}\n"
            f"Format: {cloud.metadata.source_format.upper()}\n"
            f"Points: {cloud.metadata.point_count}\n"
            f"Span X/Y/Z: {span[0]:.3f} / {span[1]:.3f} / {span[2]:.3f} {units}\n\n"
            "Suggested Parameters\n"
            f"Cell Size: {suggestion.cell_size:.3f}\n"
            f"Point Height: {suggestion.point_height_threshold:.3f}\n"
            f"Ring Radius: {suggestion.suggested_ring_radius:.3f}\n"
            f"Base Count: {suggestion.suggested_base_count}\n"
            f"Low Percentile: {suggestion.suggested_low_percentile:.1f}\n"
            f"Height Threshold: {suggestion.height_threshold:.3f}\n"
            f"Ray Count: {suggestion.ray_count}\n"
            f"Boundary Min Relief: {suggestion.boundary_min_relief:.3f}\n"
            f"Max Radius: {suggestion.max_radius:.3f}"
        )

    def _format_result_summary(self, summary: dict) -> str:
        units = summary["source_units"]
        scale = linear_unit_scale_to_meters(units)
        segmentation = summary["segmentation"]
        metrics = summary["metrics"]
        geometry = summary["geometry"]
        area_units = f"{units}^2"
        volume_units = f"{units}^3"
        length_note = ""
        area_note = ""
        volume_note = ""
        roughness_note = ""
        surface_area_note = ""
        dimensions_note = ""
        if abs(scale - 1.0) > 1e-12:
            length_note = (
                f" ({metrics['peak_height_m']:.3f} m)"
            )
            area_note = (
                f" ({metrics['footprint_area_m2']:.3f} m^2)"
            )
            volume_note = (
                f" ({metrics['volume_m3']:.3f} m^3)"
            )
            roughness_note = (
                f" ({geometry['mean_roughness_m']:.4f} m)"
            )
            surface_area_note = f" ({geometry['surface_area_m2']:.3f} m^2)"
            dimensions_note = (
                f" ({geometry['length_m']:.3f} / {geometry['width_m']:.3f} / {geometry['height_m']:.3f} m)"
            )
        return (
            "Main Results\n\n"
            f"Mode: {summary['mode']}\n"
            f"Points in Segment: {segmentation['segmented_point_count']}\n"
            f"Selected Cells: {segmentation['selected_cell_count']}\n"
            f"Stockpile Height: {metrics['peak_height']:.3f} {units}{length_note}\n"
            f"Volume ({summary['parameters']['volume_method']}): {metrics['volume']:.3f} {volume_units}{volume_note}\n"
            f"Footprint Area: {metrics['footprint_area']:.3f} {area_units}{area_note}\n"
            f"Surface Area: {geometry['surface_area']:.3f} {area_units}{surface_area_note}\n"
            f"Length / Width / Height: {geometry['length']:.3f} / {geometry['width']:.3f} / {geometry['height']:.3f} {units}{dimensions_note}\n"
            f"Principal Azimuth: {geometry['principal_azimuth_deg']:.2f} deg\n"
            f"Mean Slope: {geometry['mean_slope_deg']:.2f} deg\n"
            f"Max Slope: {geometry['max_slope_deg']:.2f} deg\n"
            f"Mean Curvature: {geometry['mean_curvature']:.5f}\n"
            f"Mean Roughness: {geometry['mean_roughness']:.4f} {units}{roughness_note}\n\n"
            f"Units: {units}\n"
            f"Segment File: {Path(summary['paths']['segmented_cloud']).name if summary['paths']['segmented_cloud'] else '-'}\n"
            "Full JSON is still saved to the report file."
        )


def build_default_output_paths(input_path: Path) -> tuple[Path, Path]:
    stem = input_path.stem
    parent = input_path.parent
    segmented_path = parent / f"{stem}_gui_segmented.xyz"
    report_path = parent / f"{stem}_gui_report.json"
    return segmented_path, report_path


def suggest_gui_parameters(cloud: PointCloudData) -> GuiParameterSuggestion:
    span_xyz = np.asarray(cloud.metadata.bounds.span_xyz, dtype=np.float64)
    horizontal_span = span_xyz[:2]
    horizontal_extent = float(np.linalg.norm(horizontal_span))
    point_count = max(int(cloud.metadata.point_count), 1)
    footprint = max(float(horizontal_span[0] * horizontal_span[1]), 1e-9)
    density = point_count / footprint

    cell_size = np.clip(horizontal_extent / 35.0, 0.08, 0.35)
    point_height_threshold = np.clip(span_xyz[2] * 0.04, 0.03, 0.12)
    suggested_ring_radius = np.clip(horizontal_extent * 0.38, 1.2, 4.5)
    suggested_base_count = int(np.clip(round(horizontal_extent * 2.2), 8, 16))
    suggested_low_percentile = float(np.clip(25.0 + horizontal_extent, 25.0, 45.0))
    height_threshold = np.clip(span_xyz[2] * 0.06, 0.04, 0.14)
    min_region_cells = int(np.clip(round(horizontal_extent * 1.5), 6, 18))
    ray_count = int(np.clip(round(horizontal_extent * 14.0), 36, 96))
    boundary_min_relief = np.clip(span_xyz[2] * 0.08, 0.05, 0.18)
    boundary_expand_factor = 0.85 if horizontal_extent > 6.0 else 0.9
    max_radius = np.clip(horizontal_extent * 0.55, 2.0, 6.0)

    voxel_size = None
    if density > 300.0:
        voxel_size = round(cell_size * 0.35, 3)

    outlier_mean_k = None
    outlier_multiplier = None
    if density > 120.0:
        outlier_mean_k = 16
        outlier_multiplier = 2.5

    return GuiParameterSuggestion(
        voxel_size=voxel_size,
        outlier_mean_k=outlier_mean_k,
        outlier_multiplier=outlier_multiplier,
        cell_size=round(float(cell_size), 3),
        point_height_threshold=round(float(point_height_threshold), 3),
        suggested_ring_radius=round(float(suggested_ring_radius), 3),
        suggested_base_count=suggested_base_count,
        suggested_low_percentile=round(float(suggested_low_percentile), 1),
        height_threshold=round(float(height_threshold), 3),
        min_region_cells=min_region_cells,
        ray_count=ray_count,
        boundary_min_relief=round(float(boundary_min_relief), 3),
        boundary_expand_factor=round(float(boundary_expand_factor), 3),
        max_radius=round(float(max_radius), 3),
    )


def _hex_to_rgb(color: str) -> np.ndarray:
    raw = color.lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected #RRGGBB color, got: {color}")
    return np.array(
        [int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)],
        dtype=np.float64,
    ) / 255.0


def main() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = StockpileGuiWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
