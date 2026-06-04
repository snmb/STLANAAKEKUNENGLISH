from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from stl_hole_tool import __version__
from stl_hole_tool.engine import HoleSpec, apply_hole, build_cutter, build_preview_cutter, load_mesh_file, save_mesh_file
from stl_hole_tool.mesh import Mesh
from stl_hole_tool.data import load_table
from stl_hole_tool.gui.performance import (
    GuiPerformanceSettings,
    PerfTimer,
    RaycastCache,
    cutter_priority_faces,
    downsample_mesh_faces,
    quick_mesh_summary,
)
from stl_hole_tool.gui.viewer import MeshViewport, PickResult


class BooleanWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, mesh: Mesh, spec: HoleSpec, settings: GuiPerformanceSettings) -> None:
        super().__init__()
        self.mesh = mesh
        self.spec = spec
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            timer = PerfTimer()
            result = apply_hole(self.mesh, self.spec, run_diagnostics=False)
            boolean_ms = timer.ms()

            display_timer = PerfTimer()
            priority_faces = cutter_priority_faces(result.mesh, result.cutter)
            display_limit = _display_triangle_limit_for_spec(self.spec, self.settings)
            display_mesh, lightened = downsample_mesh_faces(result.mesh, display_limit, priority_faces)
            display_ms = display_timer.ms()

            ray_timer = PerfTimer()
            raycast_cache = RaycastCache(result.mesh, self.settings.raycast_triangle_limit)
            ray_ms = ray_timer.ms()

            self.finished.emit((result, boolean_ms, display_mesh, lightened, raycast_cache, display_ms, ray_ms))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def _uses_real_thread_geometry(spec: HoleSpec | None) -> bool:
    return spec is not None and spec.hole_type in {"metric-thread", "inch-thread"} and spec.thread_geometry_mode == "thread"


def _display_triangle_limit_for_spec(spec: HoleSpec | None, settings: GuiPerformanceSettings) -> int:
    if _uses_real_thread_geometry(spec):
        return max(settings.display_triangle_limit, settings.thread_display_triangle_limit)
    return settings.display_triangle_limit


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"STL穴あけくん {__version__}")
        self.resize(1180, 760)

        self.settings = GuiPerformanceSettings()
        self.mesh: Mesh | None = None
        self.display_mesh: Mesh | None = None
        self.raycast_cache: RaycastCache | None = None
        self.mesh_path: Path | None = None
        self.undo_stack: list[Mesh] = []
        self.busy = False
        self.worker_thread: QThread | None = None
        self.worker: BooleanWorker | None = None
        self.selected_point_world: tuple[float, float, float] | None = None
        self.selected_face_index: int | None = None
        self.selected_face_normal_world: tuple[float, float, float] | None = None
        self.selected_ray_origin: tuple[float, float, float] | None = None
        self.selected_ray_direction: tuple[float, float, float] | None = None
        self.selected_mesh_transform: tuple[tuple[float, float, float, float], ...] | None = None
        self._last_auto_clearance = 0.0

        self.viewer = MeshViewport()
        self.viewer.display_triangle_limit = self.settings.display_triangle_limit
        self.viewer.interactive_triangle_limit = self.settings.interactive_triangle_limit
        self.viewer.render_resolution_scale = self.settings.render_resolution_scale
        self.viewer.interactive_render_resolution_scale = self.settings.interactive_render_resolution_scale
        self.viewer.depth_buffer_triangle_limit = self.settings.depth_buffer_triangle_limit
        self.viewer.enable_debug_overlays = self.settings.enable_debug_overlays
        self.viewer.selection_changed.connect(self._on_selection_changed)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(self.settings.log_max_lines)
        self.log_box.setFixedHeight(135)

        self.info_label = QLabel("STL未読み込み")
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.position_label = QLabel("クリック位置: 未選択")
        self.position_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._build_actions()
        self._build_ui()
        self._update_pitch_choices()
        self._update_controls()
        self._log("起動しました。ブラウザは使用しません。")

    def _build_actions(self) -> None:
        open_action = QAction("開く", self)
        open_action.triggered.connect(self.open_stl)
        save_action = QAction("名前を付けて保存", self)
        save_action.triggered.connect(self.save_as)
        undo_action = QAction("Undo", self)
        undo_action.triggered.connect(self.undo)
        fit_action = QAction("フィット", self)
        fit_action.triggered.connect(self.viewer.fit_view)
        iso_action = QAction("等角", self)
        iso_action.triggered.connect(lambda: self._set_camera_preset("iso"))
        top_action = QAction("上", self)
        top_action.triggered.connect(lambda: self._set_camera_preset("top"))
        front_action = QAction("正面", self)
        front_action.triggered.connect(lambda: self._set_camera_preset("front"))
        back_action = QAction("背面", self)
        back_action.triggered.connect(lambda: self._set_camera_preset("back"))
        right_action = QAction("右", self)
        right_action.triggered.connect(lambda: self._set_camera_preset("right"))

        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addAction(open_action)
        toolbar.addAction(save_action)
        toolbar.addAction(undo_action)
        toolbar.addSeparator()
        toolbar.addAction(fit_action)
        toolbar.addAction(iso_action)
        toolbar.addAction(top_action)
        toolbar.addAction(front_action)
        toolbar.addAction(back_action)
        toolbar.addAction(right_action)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.addWidget(self.viewer)
        main_splitter.addWidget(self._build_side_panel())
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 0)

        root_layout.addWidget(main_splitter, 1)
        root_layout.addWidget(self.log_box, 0)
        self.setCentralWidget(root)

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(320)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 0, 0, 0)
        layout.setSpacing(8)

        file_buttons = QHBoxLayout()
        self.open_button = QPushButton("開く")
        self.open_button.clicked.connect(self.open_stl)
        self.save_button = QPushButton("名前を付けて保存")
        self.save_button.clicked.connect(self.save_as)
        file_buttons.addWidget(self.open_button)
        file_buttons.addWidget(self.save_button)
        layout.addLayout(file_buttons)

        layout.addWidget(_separator())
        layout.addWidget(QLabel("モデル情報"))
        layout.addWidget(self.info_label)
        layout.addWidget(self.position_label)
        layout.addWidget(_separator())

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.hole_type_combo = QComboBox()
        self.hole_type_combo.addItem("丸穴", "round")
        self.hole_type_combo.addItem("マグネットポケット", "magnet")
        self.hole_type_combo.addItem("六角ナットポケット", "hex-nut")
        self.hole_type_combo.addItem("メートルねじ穴", "metric-thread")
        inch_index = self.hole_type_combo.count()
        self.hole_type_combo.addItem("インチねじ穴（次版）", "inch-thread")
        inch_item = self.hole_type_combo.model().item(inch_index)
        if inch_item is not None:
            inch_item.setEnabled(False)
        self.hole_type_combo.currentIndexChanged.connect(self._on_hole_type_changed)
        form.addRow("穴タイプ", self.hole_type_combo)

        self.nut_size_combo = QComboBox()
        for size in ["M1", "M1.2", "M1.4", "M1.6", "M2", "M2.5", "M3", "M4", "M5", "M6", "M8", "M10"]:
            self.nut_size_combo.addItem(size)
        self.nut_size_combo.setCurrentText("M3")
        form.addRow("ナットサイズ", self.nut_size_combo)

        self.thread_size_combo = QComboBox()
        for size in ["M1", "M1.2", "M1.4", "M1.6", "M2", "M2.5", "M3", "M4", "M5", "M6", "M8", "M10"]:
            self.thread_size_combo.addItem(size)
        self.thread_size_combo.setCurrentText("M3")
        self.thread_size_combo.currentIndexChanged.connect(self._update_pitch_choices)
        form.addRow("ねじサイズ", self.thread_size_combo)

        self.pitch_combo = QComboBox()
        form.addRow("ピッチ", self.pitch_combo)

        self.thread_mode_combo = QComboBox()
        self.thread_mode_combo.addItem("ねじ山あり", "thread")
        self.thread_mode_combo.addItem("下穴のみ（安定）", "tap-drill")
        form.addRow("ねじ加工", self.thread_mode_combo)

        self.diameter_spin = _double_spin(0.1, 500.0, 4.0, " mm")
        form.addRow("直径", self.diameter_spin)
        self.depth_spin = _double_spin(0.1, 500.0, 8.0, " mm")
        form.addRow("深さ", self.depth_spin)
        self.through_check = QCheckBox("貫通")
        self.through_check.toggled.connect(self._update_controls)
        form.addRow("貫通 / 止まり", self.through_check)
        self.clearance_spin = _double_spin(-5.0, 20.0, 0.0, " mm")
        self.clearance_spin.setSingleStep(0.05)
        form.addRow("クリアランス（ねじは半径）", self.clearance_spin)

        self.normal_mode_combo = QComboBox()
        self.normal_mode_combo.addItem("選択面の法線", "selected")
        self.normal_mode_combo.addItem("X方向", "x")
        self.normal_mode_combo.addItem("Y方向", "y")
        self.normal_mode_combo.addItem("Z方向", "z")
        self.normal_mode_combo.addItem("手入力ベクトル", "manual")
        self.normal_mode_combo.currentIndexChanged.connect(self._update_controls)
        form.addRow("法線方向", self.normal_mode_combo)

        normal_row = QHBoxLayout()
        self.normal_x_spin = _double_spin(-1.0, 1.0, 0.0, "")
        self.normal_y_spin = _double_spin(-1.0, 1.0, 0.0, "")
        self.normal_z_spin = _double_spin(-1.0, 1.0, -1.0, "")
        normal_row.addWidget(self.normal_x_spin)
        normal_row.addWidget(self.normal_y_spin)
        normal_row.addWidget(self.normal_z_spin)
        form.addRow("手入力 XYZ", normal_row)

        layout.addLayout(form)
        layout.addWidget(_separator())

        self.preview_button = QPushButton("プレビュー")
        self.preview_button.clicked.connect(self.preview)
        self.clear_preview_button = QPushButton("プレビューを消す")
        self.clear_preview_button.clicked.connect(self.clear_preview)
        self.execute_button = QPushButton("実行")
        self.execute_button.clicked.connect(self.execute)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)

        layout.addWidget(self.preview_button)
        layout.addWidget(self.clear_preview_button)
        layout.addWidget(self.execute_button)
        layout.addWidget(self.undo_button)
        layout.addStretch(1)
        return panel

    def open_stl(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "STLを開く", "", "STL files (*.stl);;All files (*.*)")
        if not path:
            return
        try:
            load_timer = PerfTimer()
            mesh = load_mesh_file(path)
            load_ms = load_timer.ms()
        except Exception as exc:  # noqa: BLE001 - GUI must remain alive.
            self._show_error("STL読み込み失敗", exc)
            self._log(f"STL読み込み失敗: {exc}")
            return

        self.mesh = mesh
        self.mesh_path = Path(path)
        self.undo_stack.clear()
        self._clear_selection()
        self._prepare_scene(mesh, preserve_camera=False)
        self._update_model_info()
        self._update_controls()
        self._update_pitch_choices()
        self._log(f"STLを読み込みました: {self.mesh_path.name}")
        self._log(f"計測: STL読み込み時間={load_ms:.1f} ms")

    def save_as(self) -> None:
        if self.mesh is None:
            self._show_message("保存できません", "STLを先に開いてください。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "名前を付けて保存", "processed.stl", "STL files (*.stl);;All files (*.*)")
        if not path:
            return
        try:
            save_mesh_file(path, self.mesh)
        except Exception as exc:  # noqa: BLE001
            self._show_error("保存失敗", exc)
            self._log(f"保存失敗: {exc}")
            return
        self._log(f"STLを保存しました: {path}")

    def preview(self) -> None:
        if self.mesh is None:
            self._show_message("プレビューできません", "STLを先に開いてください。")
            return
        try:
            spec = self._hole_spec()
            timer = PerfTimer()
            cutter, warnings, _ = build_preview_cutter(self.mesh, spec, self.settings.preview_segments)
            self.viewer.set_preview_triangles(cutter.surface_triangles())
            self._update_viewer_debug_marker(cutter)
            preview_ms = timer.ms()
        except Exception as exc:  # noqa: BLE001
            self._show_error("プレビュー失敗", exc)
            self._log(f"プレビュー失敗: {exc}")
            return
        self._log("プレビューを作成しました")
        if spec.hole_type in {"metric-thread", "inch-thread"}:
            self._log("thread preview simplified")
        self._log(f"計測: プレビュー生成時間={preview_ms:.1f} ms")
        self._log_cutter_debug("プレビュー", spec, cutter)
        for warning in warnings:
            self._log(f"警告: {warning}")

    def clear_preview(self) -> None:
        self.viewer.clear_preview()
        self._log("プレビューを消しました")

    def execute(self) -> None:
        if self.mesh is None:
            self._show_message("実行できません", "STLを先に開いてください。")
            return
        if self.busy:
            self._log("処理中です")
            return
        try:
            spec = self._hole_spec()
        except Exception as exc:  # noqa: BLE001
            self._show_error("設定エラー", exc)
            self._log(f"設定エラー: {exc}")
            return

        self.undo_stack.append(self.mesh)
        self._set_busy(True)
        self.statusBar().showMessage("穴加工を実行中...")
        self._log("穴加工を開始しました")
        if spec.hole_type == "metric-thread":
            if spec.thread_geometry_mode == "thread":
                self._log(f"メートルねじ穴: 実ねじ山で加工します（segments_per_turn={spec.segments_per_turn}）")
            else:
                self._log("メートルねじ穴: 下穴のみで加工します")
            clearance = float(spec.clearance_mm or 0.0)
            self._log(f"ねじ穴クリアランス: 半径+{clearance:.3f} mm / 直径+{clearance * 2.0:.3f} mm")
        self.worker_thread = QThread(self)
        self.worker = BooleanWorker(self.mesh, spec, self.settings)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished.connect(lambda payload, s=spec: self._on_boolean_finished(payload, s))
        self.worker.failed.connect(self._on_boolean_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.finished.connect(self._clear_worker_refs)
        self.worker_thread.start()

    def undo(self) -> None:
        if not self.undo_stack:
            self._log("Undo対象がありません")
            return
        self.mesh = self.undo_stack.pop()
        self._prepare_scene(self.mesh, preserve_camera=True)
        self.viewer.clear_preview()
        self._update_model_info()
        self._update_controls()
        self._log("Undoしました")

    @Slot(object)
    def _on_boolean_finished(self, payload, spec: HoleSpec) -> None:
        result, boolean_ms, display_mesh, lightened, raycast_cache, display_ms, ray_ms = payload
        self.mesh = result.mesh
        self.display_mesh = display_mesh
        self.raycast_cache = raycast_cache
        view_timer = PerfTimer()
        self.viewer.depth_buffer_display = True
        self._apply_viewer_triangle_limits(spec)
        self.viewer.set_scene(self.display_mesh, self.raycast_cache, preserve_camera=True)
        view_ms = view_timer.ms()
        self._update_viewer_debug_marker(result.cutter)
        self._update_model_info()
        self._set_busy(False)
        self.statusBar().showMessage("穴加工が完了しました", 5000)
        self._log("穴加工を実行しました")
        if lightened:
            self._log("表示用に軽量化しています。加工は元メッシュで行います。")
        self._log(
            "計測: "
            f"ブーリアン実行時間={boolean_ms:.1f} ms, "
            f"表示メッシュ作成時間={display_ms:.1f} ms, "
            f"raycast構築時間={ray_ms:.1f} ms, "
            f"3Dビュー更新時間={view_ms:.1f} ms, "
            f"display_triangles={len(self.display_mesh.faces) if self.display_mesh is not None else 0}, "
            f"raycast_triangles={self.raycast_cache.triangle_count if self.raycast_cache is not None else 0}"
        )
        self._log_cutter_debug("実行", spec, result.cutter)
        for warning in result.warnings:
            self._log(f"警告: {warning}")
        self._update_controls()

    @Slot(str)
    def _on_boolean_failed(self, message: str) -> None:
        if self.undo_stack:
            self.undo_stack.pop()
        self._set_busy(False)
        self.statusBar().showMessage("ブーリアンに失敗しました", 5000)
        self._show_error("ブーリアンに失敗しました", Exception(message))
        self._log(f"ブーリアンに失敗しました: {message}")

    @Slot()
    def _clear_worker_refs(self) -> None:
        self.worker = None
        self.worker_thread = None

    def _hole_spec(self) -> HoleSpec:
        if self.selected_point_world is None:
            raise ValueError("クリック位置未選択です。モデル上をクリックしてください。")
        cut_direction = self._selected_cut_direction_vector()
        hole_type = self.hole_type_combo.currentData()
        through = self.through_check.isChecked()
        depth = None if through else self.depth_spin.value()
        spec = HoleSpec(
            hole_type=hole_type,
            point=self.selected_point_world,
            normal=cut_direction,
            diameter_mm=self.diameter_spin.value(),
            depth_mm=depth,
            through=through,
            clearance_mm=self.clearance_spin.value(),
            segments=self.settings.execution_segments,
            segments_per_turn=self.settings.execution_segments_per_turn,
            max_subdivisions=self.settings.execution_max_subdivisions,
            through_from_entry=True,
        )
        if hole_type == "hex-nut":
            spec.size = self.nut_size_combo.currentText()
            spec.diameter_mm = None
        elif hole_type == "metric-thread":
            spec.size = self.thread_size_combo.currentText()
            spec.pitch_mm = float(self.pitch_combo.currentData())
            spec.diameter_mm = None
            spec.thread_geometry_mode = self.thread_mode_combo.currentData() or "thread"
            if spec.thread_geometry_mode == "thread":
                spec.segments_per_turn = self.settings.thread_execution_segments_per_turn
        return spec

    def _prepare_scene(self, mesh: Mesh, preserve_camera: bool) -> None:
        display_timer = PerfTimer()
        self.viewer.depth_buffer_display = True
        self._apply_viewer_triangle_limits(None)
        self.display_mesh, lightened = downsample_mesh_faces(mesh, self.settings.display_triangle_limit)
        display_ms = display_timer.ms()

        ray_timer = PerfTimer()
        self.raycast_cache = RaycastCache(mesh, self.settings.raycast_triangle_limit)
        ray_ms = ray_timer.ms()

        view_timer = PerfTimer()
        self.viewer.set_scene(self.display_mesh, self.raycast_cache, preserve_camera=preserve_camera)
        view_ms = view_timer.ms()

        if lightened:
            self._log("表示用に軽量化しています。加工は元メッシュで行います。")
        self._log(
            "計測: "
            f"表示メッシュ作成時間={display_ms:.1f} ms, "
            f"raycast構築時間={ray_ms:.1f} ms, "
            f"3Dビュー更新時間={view_ms:.1f} ms, "
            f"display_triangles={len(self.display_mesh.faces) if self.display_mesh is not None else 0}, "
            f"raycast_triangles={self.raycast_cache.triangle_count if self.raycast_cache is not None else 0}"
        )

    def _clear_selection(self) -> None:
        self.selected_point_world = None
        self.selected_face_index = None
        self.selected_face_normal_world = None
        self.selected_ray_origin = None
        self.selected_ray_direction = None
        self.selected_mesh_transform = None

    def _apply_viewer_triangle_limits(self, spec: HoleSpec | None) -> None:
        self.viewer.display_triangle_limit = _display_triangle_limit_for_spec(spec, self.settings)
        self.viewer.interactive_triangle_limit = self.settings.interactive_triangle_limit
        self.viewer.render_resolution_scale = self.settings.render_resolution_scale
        self.viewer.interactive_render_resolution_scale = self.settings.interactive_render_resolution_scale
        self.viewer.depth_buffer_triangle_limit = self.settings.depth_buffer_triangle_limit

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()
        self._update_controls()

    def _set_camera_preset(self, preset: str) -> None:
        self.viewer.set_camera_preset(preset)
        self._log(f"カメラ: {preset}")

    def _on_hole_type_changed(self) -> None:
        self._apply_hole_type_clearance_default()
        self._update_controls()

    def _apply_hole_type_clearance_default(self) -> None:
        if not hasattr(self, "clearance_spin"):
            return
        default = self._default_clearance_for_hole_type(self.hole_type_combo.currentData())
        current = self.clearance_spin.value()
        if abs(current - self._last_auto_clearance) < 1e-9:
            self.clearance_spin.blockSignals(True)
            self.clearance_spin.setValue(default)
            self.clearance_spin.blockSignals(False)
        self._last_auto_clearance = default

    def _default_clearance_for_hole_type(self, hole_type: str) -> float:
        if hole_type in {"metric-thread", "inch-thread"}:
            return 0.1
        return 0.0

    def _selected_cut_direction_vector(self) -> tuple[float, float, float]:
        mode = self.normal_mode_combo.currentData()
        if mode == "selected":
            if self.selected_face_normal_world is None:
                raise ValueError("選択面の法線がありません。モデル上をクリックしてください。")
            normal = np.array(self.selected_face_normal_world, dtype=float)
            cut_direction = -normal / np.linalg.norm(normal)
            return tuple(float(v) for v in cut_direction)
        if mode == "x":
            return (1.0, 0.0, 0.0)
        if mode == "y":
            return (0.0, 1.0, 0.0)
        if mode == "z":
            return (0.0, 0.0, -1.0)
        vector = np.array([self.normal_x_spin.value(), self.normal_y_spin.value(), self.normal_z_spin.value()], dtype=float)
        if float(np.linalg.norm(vector)) <= 1e-9:
            raise ValueError("手入力ベクトルがゼロです。")
        vector = vector / np.linalg.norm(vector)
        return tuple(float(v) for v in vector)

    def _on_selection_changed(self, pick: PickResult) -> None:
        self.selected_point_world = pick.point
        self.selected_face_index = pick.face_index
        self.selected_face_normal_world = pick.face_normal
        self.selected_ray_origin = pick.ray_origin
        self.selected_ray_direction = pick.ray_direction
        self.selected_mesh_transform = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        cut_direction = self._selected_cut_direction_vector()
        self.position_label.setText(
            "クリック位置: "
            f"X={pick.point[0]:.3f}, Y={pick.point[1]:.3f}, Z={pick.point[2]:.3f}\n"
            f"面法線: NX={pick.face_normal[0]:.3f}, NY={pick.face_normal[1]:.3f}, NZ={pick.face_normal[2]:.3f}\n"
            f"掘削方向: DX={cut_direction[0]:.3f}, DY={cut_direction[1]:.3f}, DZ={cut_direction[2]:.3f}"
        )
        self._log(
            "クリック位置: "
            f"selected_point_world=({pick.point[0]:.3f}, {pick.point[1]:.3f}, {pick.point[2]:.3f}), "
            f"selected_face_index={pick.face_index}, "
            f"selected_face_normal_world=({pick.face_normal[0]:.3f}, {pick.face_normal[1]:.3f}, {pick.face_normal[2]:.3f}), "
            f"selected_ray_origin=({pick.ray_origin[0]:.3f}, {pick.ray_origin[1]:.3f}, {pick.ray_origin[2]:.3f}), "
            f"selected_ray_direction=({pick.ray_direction[0]:.3f}, {pick.ray_direction[1]:.3f}, {pick.ray_direction[2]:.3f}), "
            f"cut_direction=({cut_direction[0]:.3f}, {cut_direction[1]:.3f}, {cut_direction[2]:.3f})"
        )
        try:
            spec = self._hole_spec()
            cutter, _, _ = build_cutter(self.mesh, spec) if self.mesh is not None else (None, [], spec)
            if cutter is not None:
                self._update_viewer_debug_marker(cutter)
                self._log_cutter_debug("クリック時設定", spec, cutter)
        except Exception as exc:  # noqa: BLE001
            self._log(f"クリック時設定ログ作成をスキップ: {exc}")
        self._update_controls()

    def _update_model_info(self) -> None:
        if self.mesh is None:
            self.info_label.setText("STL未読み込み")
            return
        stats = quick_mesh_summary(self.mesh)
        bbox = stats["bbox_size_mm"]
        name = self.mesh_path.name if self.mesh_path else "(未保存)"
        self.info_label.setText(
            f"ファイル名: {name}\n"
            f"三角形数: {stats['triangles']}\n"
            f"頂点数: {stats['vertices']}\n"
            f"バウンディングボックス: {bbox[0]:.3f} x {bbox[1]:.3f} x {bbox[2]:.3f} mm\n"
            f"推定サイズ: {stats['estimated_size_mm']:.3f} mm"
        )

    def _update_controls(self) -> None:
        has_mesh = self.mesh is not None
        has_selection = self.selected_point_world is not None
        hole_type = self.hole_type_combo.currentData()
        editable = not self.busy
        self.open_button.setEnabled(editable)
        self.preview_button.setEnabled(editable and has_mesh and has_selection)
        self.execute_button.setEnabled(editable and has_mesh and has_selection)
        self.save_button.setEnabled(editable and has_mesh)
        self.undo_button.setEnabled(editable and bool(self.undo_stack))
        self.nut_size_combo.setEnabled(editable and hole_type == "hex-nut")
        self.thread_size_combo.setEnabled(editable and hole_type == "metric-thread")
        self.pitch_combo.setEnabled(editable and hole_type == "metric-thread")
        self.thread_mode_combo.setEnabled(editable and hole_type == "metric-thread")
        self.diameter_spin.setEnabled(editable and hole_type in {"round", "magnet"})
        self.depth_spin.setEnabled(editable and not self.through_check.isChecked())
        manual = self.normal_mode_combo.currentData() == "manual"
        self.normal_x_spin.setEnabled(editable and manual)
        self.normal_y_spin.setEnabled(editable and manual)
        self.normal_z_spin.setEnabled(editable and manual)

    def _update_pitch_choices(self) -> None:
        current = self.pitch_combo.currentData()
        self.pitch_combo.blockSignals(True)
        self.pitch_combo.clear()
        try:
            table = load_table("metric_threads.json")
            item = table[self.thread_size_combo.currentText()]
            default_pitch = float(item["default_pitch_mm"])
            pitches = [float(v) for v in item.get("pitches_mm", [default_pitch])]
        except Exception:  # noqa: BLE001
            default_pitch = 0.5
            pitches = [0.5]
        for pitch in pitches:
            label = f"{pitch:g} mm"
            if abs(pitch - default_pitch) < 1e-9:
                label += " (並目)"
            self.pitch_combo.addItem(label, pitch)
        if current is not None:
            for index in range(self.pitch_combo.count()):
                if abs(float(self.pitch_combo.itemData(index)) - float(current)) < 1e-9:
                    self.pitch_combo.setCurrentIndex(index)
                    break
        self.pitch_combo.blockSignals(False)

    def _update_viewer_debug_marker(self, cutter) -> None:
        if self.selected_point_world is None or self.selected_face_normal_world is None:
            return
        cut_direction = self._selected_cut_direction_vector()
        center = _cutter_center(cutter)
        self.viewer.set_selection_debug(self.selected_point_world, self.selected_face_normal_world, cut_direction, center)

    def _log_cutter_debug(self, label: str, spec: HoleSpec, cutter) -> None:
        center = _cutter_center(cutter)
        length = _cutter_length(cutter)
        cut_direction = tuple(float(v) for v in cutter.frame.z_axis)
        self._log(
            f"{label}: "
            f"hole_type={spec.hole_type}, "
            f"depth={spec.depth_mm}, "
            f"selected_point_world={_fmt_tuple(spec.point)}, "
            f"selected_face_index={self.selected_face_index}, "
            f"selected_face_normal_world={_fmt_tuple(self.selected_face_normal_world)}, "
            f"cut_direction={_fmt_tuple(cut_direction)}, "
            f"cutter_center={_fmt_tuple(center)}, "
            f"cutter_length={length:.3f}"
        )

    def _log(self, message: str) -> None:
        self.log_box.appendPlainText(message)

    def _show_error(self, title: str, exc: Exception) -> None:
        QMessageBox.critical(self, title, str(exc))

    def _show_message(self, title: str, message: str) -> None:
        QMessageBox.information(self, title, message)


def _double_spin(minimum: float, maximum: float, value: float, suffix: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setDecimals(3)
    spin.setSingleStep(0.1)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    return spin


def _separator() -> QFrame:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.HLine)
    frame.setFrameShadow(QFrame.Shadow.Sunken)
    frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return frame


def _cutter_length(cutter) -> float:
    summary = cutter.summary()
    for key in ("length_mm", "depth_mm"):
        if key in summary:
            return float(summary[key])
    raise ValueError("cutter summary does not include length_mm")


def _cutter_center(cutter) -> tuple[float, float, float]:
    length = _cutter_length(cutter)
    center = cutter.frame.origin + cutter.frame.z_axis * (length / 2.0)
    return tuple(float(v) for v in center)


def _fmt_tuple(value) -> str:
    if value is None:
        return "(None)"
    return "(" + ", ".join(f"{float(v):.3f}" for v in value) + ")"


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("STL穴あけくん")
    app.setApplicationVersion(__version__)
    _apply_reference_style(app)
    window = MainWindow()
    window.show()
    return app.exec()


def _apply_reference_style(app: QApplication) -> None:
    app.setStyleSheet(
        """
        QWidget {
            background: #20242b;
            color: #e7edf5;
            font-size: 12px;
        }
        QMainWindow, QFrame {
            background: #20242b;
        }
        QToolBar {
            background: #171b21;
            border: 0;
            border-bottom: 1px solid #303847;
            spacing: 4px;
        }
        QToolButton, QPushButton {
            background: #2b6cb0;
            color: #ffffff;
            border: 1px solid #3b82c4;
            border-radius: 4px;
            padding: 5px 10px;
        }
        QToolButton:hover, QPushButton:hover {
            background: #327bc7;
            border-color: #63a7e8;
        }
        QToolButton:pressed, QPushButton:pressed {
            background: #245a95;
        }
        QPushButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {
            background: #2d333d;
            color: #8490a0;
            border-color: #3a4350;
        }
        QComboBox, QDoubleSpinBox, QPlainTextEdit {
            background: #151a20;
            color: #e7edf5;
            border: 1px solid #3a4350;
            border-radius: 4px;
            padding: 4px;
            selection-background-color: #2b6cb0;
        }
        QPlainTextEdit {
            font-family: Consolas, "Yu Gothic UI", monospace;
        }
        QLabel {
            background: transparent;
            color: #e7edf5;
        }
        QCheckBox {
            background: transparent;
            spacing: 6px;
        }
        QCheckBox::indicator {
            width: 14px;
            height: 14px;
            border: 1px solid #536273;
            background: #151a20;
            border-radius: 3px;
        }
        QCheckBox::indicator:checked {
            background: #f59e0b;
            border-color: #ffbf47;
        }
        QSplitter::handle {
            background: #303847;
        }
        QScrollBar:vertical, QScrollBar:horizontal {
            background: #151a20;
            border: 0;
        }
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
            background: #4a5568;
            border-radius: 4px;
            min-height: 20px;
            min-width: 20px;
        }
        """
    )
