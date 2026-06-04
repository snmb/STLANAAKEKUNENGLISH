from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QAction, QColor, QPalette
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QSplitter,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import stable_engine


DISPLAY_TRIANGLE_LIMIT = 70_000
BOOLEAN_TIMEOUT_SECONDS = 240.0
MAX_UNDO_STATES = 5
VIEW_READY_MESSAGE = "__STABLE_VIEW_READY__"


class WebBridge(QObject):
    picked = Signal(object)
    message = Signal(str)

    @Slot(float, float, float, float, float, float)
    def pick(self, px: float, py: float, pz: float, nx: float, ny: float, nz: float) -> None:
        self.picked.emit({"point": [px, py, pz], "normal": [nx, ny, nz]})

    @Slot(str)
    def log(self, text: str) -> None:
        self.message.emit(text)


class BooleanWorker(QObject):
    finished = Signal(object, object)

    def __init__(self, mesh: Any, spec: dict[str, Any]) -> None:
        super().__init__()
        self.mesh = mesh
        self.spec = spec

    @Slot()
    def run(self) -> None:
        try:
            result = stable_engine.apply_hole_in_process(self.mesh, self.spec, BOOLEAN_TIMEOUT_SECONDS)
            self.finished.emit(result, None)
        except Exception as exc:
            self.finished.emit(None, str(exc))


class StableMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("STLANAAKEKUN Stable 0.0.3 English")
        self.resize(1280, 820)
        self.mesh = None
        self.current_path: Path | None = None
        self.selected: dict[str, Any] | None = None
        self.undo_stack: list[Any] = []
        self.worker_thread: QThread | None = None
        self.worker: BooleanWorker | None = None
        self._web_ready = False
        self._pending_scripts: list[str] = []

        self.view = QWebEngineView()
        self.bridge = WebBridge()
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("bridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.bridge.picked.connect(self._on_picked)
        self.bridge.message.connect(self._on_web_message)
        self.view.loadFinished.connect(self._on_view_load_finished)
        self.view.setHtml(WEBGL_HTML)

        root = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(self.view)
        root.addWidget(self._build_panel())
        root.setSizes([900, 340])
        self.setCentralWidget(root)
        self._build_menu()
        self._update_controls()

    def _build_menu(self) -> None:
        toolbar = self.addToolBar("main")
        toolbar.setMovable(False)
        open_action = QAction("Open", self)
        open_action.triggered.connect(self.open_file)
        save_action = QAction("Save", self)
        save_action.triggered.connect(self.save_file)
        fit_action = QAction("Fit", self)
        fit_action.triggered.connect(lambda: self._js("fitView", {}))
        undo_action = QAction("Undo", self)
        undo_action.triggered.connect(self.undo)
        toolbar.addAction(open_action)
        toolbar.addAction(save_action)
        toolbar.addAction(undo_action)
        toolbar.addSeparator()
        toolbar.addAction(fit_action)

    def _build_panel(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        open_row = QHBoxLayout()
        open_button = QPushButton("Open")
        open_button.clicked.connect(self.open_file)
        save_button = QPushButton("Save As")
        save_button.clicked.connect(self.save_file)
        open_row.addWidget(open_button)
        open_row.addWidget(save_button)
        outer.addLayout(open_row)

        self.info_label = QLabel("Open an STL file.")
        self.info_label.setWordWrap(True)
        outer.addWidget(self.info_label)

        form = QFormLayout()
        self.hole_type = QComboBox()
        self.hole_type.addItem("Round Hole", "round")
        self.hole_type.addItem("Hex Nut Pocket", "hex-nut")
        self.hole_type.addItem("Metric Thread Hole", "metric-thread")
        self.hole_type.addItem("Magnet Pocket", "magnet")
        self.hole_type.currentIndexChanged.connect(self._update_controls)
        form.addRow("Hole Type", self.hole_type)

        self.size_combo = QComboBox()
        for size in stable_engine.THREADS_MM:
            self.size_combo.addItem(size, size)
        self.size_combo.setCurrentText("M3")
        self.size_combo.currentIndexChanged.connect(self._sync_metric_defaults)
        form.addRow("Size", self.size_combo)

        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0.1, 500.0)
        self.diameter_spin.setDecimals(3)
        self.diameter_spin.setValue(4.0)
        self.diameter_spin.setSuffix(" mm")
        form.addRow("Diameter", self.diameter_spin)

        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(0.1, 1000.0)
        self.depth_spin.setDecimals(3)
        self.depth_spin.setValue(8.0)
        self.depth_spin.setSuffix(" mm")
        form.addRow("Depth", self.depth_spin)

        self.clearance_spin = QDoubleSpinBox()
        self.clearance_spin.setRange(0.0, 5.0)
        self.clearance_spin.setDecimals(3)
        self.clearance_spin.setSingleStep(0.05)
        self.clearance_spin.setValue(0.10)
        self.clearance_spin.setSuffix(" mm")
        form.addRow("Clearance", self.clearance_spin)

        self.thread_offset_spin = QDoubleSpinBox()
        self.thread_offset_spin.setRange(0.0, 2.0)
        self.thread_offset_spin.setDecimals(3)
        self.thread_offset_spin.setSingleStep(0.05)
        self.thread_offset_spin.setValue(0.10)
        self.thread_offset_spin.setSuffix(" mm / radial")
        form.addRow("Thread Clearance", self.thread_offset_spin)

        self.through_check = QCheckBox("Through")
        form.addRow("Through / Blind", self.through_check)
        outer.addLayout(form)

        self.preview_button = QPushButton("Preview")
        self.preview_button.clicked.connect(self.preview)
        self.clear_preview_button = QPushButton("Clear Preview")
        self.clear_preview_button.clicked.connect(lambda: self._js("clearPreview", {}))
        self.execute_button = QPushButton("Execute")
        self.execute_button.clicked.connect(self.execute)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        outer.addWidget(self.preview_button)
        outer.addWidget(self.clear_preview_button)
        outer.addWidget(self.execute_button)
        outer.addWidget(self.undo_button)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setRange(0, 0)
        outer.addWidget(self.progress)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(600)
        outer.addWidget(self.log_box, 1)
        return panel

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open STL", str(Path.home()), "STL Files (*.stl);;All Files (*.*)")
        if not path:
            return
        try:
            mesh = stable_engine.load_stl(path)
            self.mesh = mesh
            self.current_path = Path(path)
            self.selected = None
            self.undo_stack.clear()
            self._send_mesh(mesh, preserve_camera=False)
            self._update_info()
            self.log(f"Loaded STL: {self.current_path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", str(exc))
            self.log(f"Load failed: {exc}")

    def save_file(self) -> None:
        if self.mesh is None:
            QMessageBox.warning(self, "Cannot Save", "No model is available to save.")
            return
        default = "edited.stl" if self.current_path is None else f"{self.current_path.stem}_stable.stl"
        path, _ = QFileDialog.getSaveFileName(self, "Save STL", default, "STL Files (*.stl)")
        if not path:
            return
        try:
            stable_engine.save_stl(path, self.mesh)
            self.log(f"Saved STL: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))
            self.log(f"Save failed: {exc}")

    def preview(self) -> None:
        if self.mesh is None or self.selected is None:
            QMessageBox.warning(self, "Cannot Preview", "Click a hole position on the model first.")
            return
        try:
            payload = stable_engine.cutter_payload(self.mesh, self._operation_spec(), preview=True)
            self._js("setPreview", payload)
            self.log("Preview created.")
        except Exception as exc:
            QMessageBox.critical(self, "Preview Failed", str(exc))
            self.log(f"Preview failed: {exc}")

    def execute(self) -> None:
        if self.mesh is None or self.selected is None:
            QMessageBox.warning(self, "Cannot Execute", "Click a hole position on the model first.")
            return
        self.undo_stack.append(self.mesh.copy())
        if len(self.undo_stack) > MAX_UNDO_STATES:
            self.undo_stack.pop(0)
        spec = self._operation_spec()
        self._set_busy(True)
        self.log("Started manifold boolean.")
        self.worker_thread = QThread(self)
        self.worker = BooleanWorker(self.mesh.copy(), spec)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._on_boolean_finished)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def undo(self) -> None:
        if not self.undo_stack:
            self.log("Nothing to undo.")
            return
        self.mesh = self.undo_stack.pop()
        self.selected = None
        self._send_mesh(self.mesh, preserve_camera=True)
        self._update_info()
        self.log("Undo completed.")

    @Slot(object, object)
    def _on_boolean_finished(self, result: Any, error: Any) -> None:
        self._set_busy(False)
        self.worker_thread = None
        self.worker = None
        if error:
            if self.undo_stack:
                self.mesh = self.undo_stack.pop()
            QMessageBox.critical(self, "Operation Failed", str(error))
            self.log(f"Operation failed: {error}")
            return
        self.mesh = result.mesh
        self.selected = None
        self._send_mesh(self.mesh, preserve_camera=True)
        self._update_info()
        self.log(f"Hole operation completed: {result.summary.get('engine')}")
        if result.summary.get("fallbackReason"):
            self.log(f"fallback reason: {result.summary.get('fallbackReason')}")
        self.log(f"Triangles: {result.summary['before']['faces']} -> {result.summary['after']['faces']}")

    def _operation_spec(self) -> dict[str, Any]:
        if self.selected is None:
            raise ValueError("No click position is selected.")
        hole_type = self.hole_type.currentData()
        return {
            "holeType": hole_type,
            "point": self.selected["point"],
            "normal": self.selected["normal"],
            "diameter": float(self.diameter_spin.value()),
            "depth": float(self.depth_spin.value()),
            "clearance": float(self.clearance_spin.value()),
            "threadRadialOffset": float(self.thread_offset_spin.value()),
            "size": self.size_combo.currentData(),
            "through": bool(self.through_check.isChecked()),
        }

    @Slot(object)
    def _on_picked(self, pick: dict[str, Any]) -> None:
        self.selected = pick
        point = pick["point"]
        normal = pick["normal"]
        self.log(
            "Click position: "
            f"X={point[0]:.3f}, Y={point[1]:.3f}, Z={point[2]:.3f}, "
            f"normal=({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})"
        )
        self._update_info()

    def _send_mesh(self, mesh: Any, preserve_camera: bool) -> None:
        payload = stable_engine.mesh_payload(mesh, DISPLAY_TRIANGLE_LIMIT)
        payload["preserveCamera"] = preserve_camera
        self._js("setMesh", payload)
        if payload.get("reduced"):
            self.log("Display mesh was simplified. Processing and saving still use the original mesh.")

    def _js(self, function_name: str, payload: dict[str, Any]) -> None:
        script = f"window.{function_name}({json.dumps(payload, ensure_ascii=False)});"
        if not self._web_ready:
            self._pending_scripts.append(script)
            return
        self.view.page().runJavaScript(script)

    @Slot(str)
    def _on_web_message(self, text: str) -> None:
        if text == VIEW_READY_MESSAGE:
            self._mark_web_ready()
            return
        self.log(text)

    @Slot(bool)
    def _on_view_load_finished(self, ok: bool) -> None:
        if ok:
            self._mark_web_ready()

    def _mark_web_ready(self) -> None:
        if self._web_ready:
            return
        self._web_ready = True
        pending = self._pending_scripts
        self._pending_scripts = []
        for script in pending:
            self.view.page().runJavaScript(script)

    def _update_info(self) -> None:
        if self.mesh is None:
            self.info_label.setText("Open an STL file.")
            return
        summary = stable_engine.mesh_summary(self.mesh)
        name = "-" if self.current_path is None else self.current_path.name
        ext = summary["extents"]
        selected = ""
        if self.selected:
            p = self.selected["point"]
            n = self.selected["normal"]
            selected = f"\nClick: X={p[0]:.3f}, Y={p[1]:.3f}, Z={p[2]:.3f}\nNormal: NX={n[0]:.3f}, NY={n[1]:.3f}, NZ={n[2]:.3f}"
        self.info_label.setText(
            f"File: {name}\n"
            f"Triangles: {summary['faces']}\n"
            f"Vertices: {summary['vertices']}\n"
            f"Size: {ext[0]:.3f} x {ext[1]:.3f} x {ext[2]:.3f} mm\n"
            f"watertight: {summary['watertight']}{selected}"
        )

    def _update_controls(self) -> None:
        hole_type = self.hole_type.currentData()
        is_thread = hole_type == "metric-thread"
        is_hex = hole_type == "hex-nut"
        self.size_combo.setEnabled(is_thread or is_hex)
        self.diameter_spin.setEnabled(hole_type in {"round", "magnet"})
        self.thread_offset_spin.setEnabled(is_thread)
        if is_thread:
            self.clearance_spin.setValue(0.0)
            self.thread_offset_spin.setValue(0.10)
        self._sync_metric_defaults()

    def _sync_metric_defaults(self) -> None:
        if self.hole_type.currentData() == "hex-nut":
            size = str(self.size_combo.currentData())
            flat, depth = stable_engine.HEX_NUTS_MM.get(size, stable_engine.HEX_NUTS_MM["M3"])
            self.diameter_spin.setValue(flat)
            if self.depth_spin.value() <= 8.0:
                self.depth_spin.setValue(depth)
        elif self.hole_type.currentData() == "metric-thread":
            size = str(self.size_combo.currentData())
            major, _pitch = stable_engine.THREADS_MM.get(size, stable_engine.THREADS_MM["M3"])
            self.diameter_spin.setValue(major)

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        for widget in (self.preview_button, self.execute_button, self.undo_button, self.hole_type, self.size_combo):
            widget.setEnabled(not busy)

    def log(self, text: str) -> None:
        self.log_box.appendPlainText(str(text))


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(31, 34, 38))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(232, 238, 244))
    palette.setColor(QPalette.ColorRole.Base, QColor(22, 25, 29))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 43, 49))
    palette.setColor(QPalette.ColorRole.Text, QColor(232, 238, 244))
    palette.setColor(QPalette.ColorRole.Button, QColor(43, 49, 57))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(232, 238, 244))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(86, 132, 214))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    app.setStyleSheet(
        """
        QWidget { font-size: 13px; }
        QPushButton, QComboBox, QDoubleSpinBox {
            min-height: 28px;
            border: 1px solid #465260;
            border-radius: 4px;
            padding: 3px 7px;
            background: #2b3139;
        }
        QPushButton:hover { background: #36404b; }
        QPushButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled { color: #82909f; background: #252a31; }
        QPlainTextEdit { border: 1px solid #3e4854; border-radius: 4px; }
        QLabel { line-height: 1.25; }
        """
    )


def run() -> int:
    mp.freeze_support()
    app = QApplication([])
    apply_dark_theme(app)
    window = StableMainWindow()
    window.show()
    return app.exec()


WEBGL_HTML = r"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    html, body { margin:0; width:100%; height:100%; overflow:hidden; background:#1f2226; color:#d9e2ea; font-family:Segoe UI, sans-serif; }
    #gl { display:block; width:100%; height:100%; }
    #hud { position:absolute; left:12px; top:10px; font-size:12px; color:#d9e2ea; background:rgba(20,24,28,.55); padding:6px 8px; border-radius:4px; pointer-events:none; white-space:pre; }
  </style>
  <script src="qrc:///qtwebchannel/qwebchannel.js"></script>
</head>
<body>
<canvas id="gl"></canvas>
<div id="hud">Open an STL file</div>
<script>
let bridge = null;

const canvas = document.getElementById('gl');
const hud = document.getElementById('hud');
const gl = canvas.getContext('webgl', { antialias: true, alpha: false });
if (!gl) hud.textContent = 'Could not initialize WebGL';

let model = emptyMesh();
let preview = emptyMesh();
let selectedPoint = null;
let selectedNormal = null;
let boundsCenter = [0,0,0];
let boundsDiag = 1;
let yaw = 0.7, pitch = -0.35, distance = 80, target = [0,0,0];
let dragging = false, moved = false, lastX = 0, lastY = 0, dragButton = 0;

function emptyMesh(){ return { positions:null, normals:null, triCount:0, posBuffer:null, normBuffer:null }; }
function compile(type, src){ const s=gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if(!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const vs = `
attribute vec3 aPosition; attribute vec3 aNormal;
uniform mat4 uMvp; uniform mat3 uNormalMat;
varying float vLight;
void main(){
  vec3 n = normalize(uNormalMat * aNormal);
  vLight = 0.35 + 0.65 * abs(n.z);
  gl_Position = uMvp * vec4(aPosition, 1.0);
}`;
const fs = `
precision mediump float;
uniform vec4 uColor; varying float vLight;
void main(){ gl_FragColor = vec4(uColor.rgb * vLight, uColor.a); }`;
const program = gl.createProgram();
gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(program);
const loc = {
  pos: gl.getAttribLocation(program, 'aPosition'),
  normal: gl.getAttribLocation(program, 'aNormal'),
  mvp: gl.getUniformLocation(program, 'uMvp'),
  normalMat: gl.getUniformLocation(program, 'uNormalMat'),
  color: gl.getUniformLocation(program, 'uColor')
};

function setMesh(payload){
  destroyMesh(model);
  destroyMesh(preview);
  model = buildMesh(payload);
  preview = emptyMesh();
  selectedPoint = null; selectedNormal = null;
  const s = payload.summary;
  boundsCenter = [(s.bounds[0][0]+s.bounds[1][0])/2, (s.bounds[0][1]+s.bounds[1][1])/2, (s.bounds[0][2]+s.bounds[1][2])/2];
  boundsDiag = Math.max(1, s.diag || 1);
  if(!payload.preserveCamera){ target = boundsCenter.slice(); distance = boundsDiag * 1.45; yaw = 0.7; pitch = -0.35; }
  hud.textContent = `triangles: ${payload.triangleCount}/${payload.sourceTriangleCount}` + (payload.reduced ? '\ndisplay mesh simplified' : '');
  render();
  requestAnimationFrame(render);
  setTimeout(render, 80);
}
function setPreview(payload){ destroyMesh(preview); preview = buildMesh(payload); render(); }
function clearPreview(){ destroyMesh(preview); preview = emptyMesh(); render(); }
function fitView(){ target = boundsCenter.slice(); distance = boundsDiag * 1.45; render(); }
function destroyMesh(m){
  if(!m) return;
  if(m.posBuffer) gl.deleteBuffer(m.posBuffer);
  if(m.normBuffer) gl.deleteBuffer(m.normBuffer);
  m.positions = null; m.normals = null; m.posBuffer = null; m.normBuffer = null; m.triCount = 0;
}
function buildMesh(payload){
  const m = emptyMesh();
  m.positions = new Float32Array(payload.positions || []);
  m.normals = new Float32Array(payload.normals || []);
  m.triCount = payload.triangleCount || 0;
  m.posBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, m.positions, gl.STATIC_DRAW);
  m.normBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, m.normBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, m.normals, gl.STATIC_DRAW);
  return m;
}

function resize(){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if(canvas.width !== w || canvas.height !== h){ canvas.width = w; canvas.height = h; gl.viewport(0,0,w,h); }
}
window.addEventListener('resize', render);

function render(){
  if(!gl) return;
  resize();
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  gl.clearColor(0.122,0.133,0.149,1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const cam = camera();
  const proj = perspective(45*Math.PI/180, canvas.width/Math.max(1,canvas.height), 0.01, Math.max(10000, boundsDiag*30));
  const view = lookAt(cam.eye, target, cam.up);
  const mvp = mul4(proj, view);
  drawMesh(model, mvp, view, [0.67,0.74,0.80,1.0], true);
  if(preview.triCount > 0){
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST);
    drawMesh(preview, mvp, view, [1.0,0.55,0.18,0.42], false);
    gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST);
  }
  drawMarker2D(mvp);
}
function drawMesh(m, mvp, view, color, depth){
  if(!m || !m.triCount) return;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuffer);
  gl.enableVertexAttribArray(loc.pos);
  gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, m.normBuffer);
  gl.enableVertexAttribArray(loc.normal);
  gl.vertexAttribPointer(loc.normal, 3, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(loc.mvp, false, new Float32Array(mvp));
  gl.uniformMatrix3fv(loc.normalMat, false, new Float32Array([view[0],view[1],view[2], view[4],view[5],view[6], view[8],view[9],view[10]]));
  gl.uniform4fv(loc.color, new Float32Array(color));
  gl.drawArrays(gl.TRIANGLES, 0, m.triCount*3);
}

canvas.addEventListener('mousedown', e => { dragging=true; moved=false; lastX=e.clientX; lastY=e.clientY; dragButton=e.button; });
window.addEventListener('mouseup', e => {
  if(!dragging) return;
  dragging=false;
  if(!moved && e.button === 0) pickAt(e.clientX, e.clientY);
});
window.addEventListener('mousemove', e => {
  if(!dragging) return;
  const dx=e.clientX-lastX, dy=e.clientY-lastY;
  if(Math.abs(dx)+Math.abs(dy)>2) moved=true;
  const cam=camera();
  if(dragButton===1 || e.shiftKey || dragButton===2){
    const scale = distance * 0.0015;
    target = add(target, add(scalev(cam.right, -dx*scale), scalev(cam.up, dy*scale)));
  } else {
    yaw += dx*0.008;
    pitch = clamp(pitch + dy*0.008, -1.45, 1.45);
  }
  lastX=e.clientX; lastY=e.clientY; render();
});
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 0.88 : 1.14;
  distance = clamp(distance * factor, boundsDiag*0.02, boundsDiag*20);
  render();
}, {passive:false});

function pickAt(clientX, clientY){
  if(!model.positions || model.triCount<=0) return;
  const rect=canvas.getBoundingClientRect();
  const x=(clientX-rect.left)*(canvas.width/rect.width);
  const y=(clientY-rect.top)*(canvas.height/rect.height);
  const cam=camera();
  const ndcX = 2*x/canvas.width - 1;
  const ndcY = 1 - 2*y/canvas.height;
  const tan = Math.tan(45*Math.PI/360);
  const aspect = canvas.width/Math.max(1,canvas.height);
  const dir = norm(add(cam.forward, add(scalev(cam.right, ndcX*aspect*tan), scalev(cam.up, ndcY*tan))));
  let bestT=Infinity, bestP=null, bestN=null;
  const p=model.positions;
  for(let i=0; i<p.length; i+=9){
    const a=[p[i],p[i+1],p[i+2]], b=[p[i+3],p[i+4],p[i+5]], c=[p[i+6],p[i+7],p[i+8]];
    const hit=rayTri(cam.eye, dir, a,b,c);
    if(hit && hit.t<bestT){
      bestT=hit.t; bestP=hit.p;
      let n=norm(cross(sub(b,a), sub(c,a)));
      if(dot(n, dir)>0) n=scalev(n,-1);
      bestN=n;
    }
  }
  if(bestP){
    selectedPoint=bestP; selectedNormal=bestN;
    if(bridge) bridge.pick(bestP[0],bestP[1],bestP[2],bestN[0],bestN[1],bestN[2]);
    render();
  }
}
function rayTri(o,d,a,b,c){
  const eps=1e-8, e1=sub(b,a), e2=sub(c,a), h=cross(d,e2), det=dot(e1,h);
  if(det>-eps && det<eps) return null;
  const inv=1/det, s=sub(o,a), u=inv*dot(s,h);
  if(u<0 || u>1) return null;
  const q=cross(s,e1), v=inv*dot(d,q);
  if(v<0 || u+v>1) return null;
  const t=inv*dot(e2,q);
  if(t<=eps) return null;
  return {t:t, p:add(o, scalev(d,t))};
}

function drawMarker2D(mvp){
  if(!selectedPoint){
    if(overlay){
      const ctx=overlay.getContext('2d');
      ctx.clearRect(0,0,overlay.width,overlay.height);
    }
    return;
  }
  const clip=transform4(mvp, [selectedPoint[0],selectedPoint[1],selectedPoint[2],1]);
  if(clip[3]===0) return;
  const x=(clip[0]/clip[3]*0.5+0.5)*canvas.width, y=(-clip[1]/clip[3]*0.5+0.5)*canvas.height;
  const ctx = overlayCtx();
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle='rgba(0,0,0,.9)'; ctx.lineWidth=5; cross2(ctx,x,y,12);
  ctx.strokeStyle='rgba(255,242,96,.95)'; ctx.lineWidth=2; cross2(ctx,x,y,12);
}
let overlay=null;
function overlayCtx(){
  if(!overlay){
    overlay=document.createElement('canvas'); overlay.style.position='absolute'; overlay.style.left='0'; overlay.style.top='0'; overlay.style.width='100%'; overlay.style.height='100%'; overlay.style.pointerEvents='none'; document.body.appendChild(overlay);
  }
  overlay.width=canvas.width; overlay.height=canvas.height; return overlay.getContext('2d');
}
function cross2(ctx,x,y,r){ ctx.beginPath(); ctx.moveTo(x-r,y); ctx.lineTo(x+r,y); ctx.moveTo(x,y-r); ctx.lineTo(x,y+r); ctx.stroke(); ctx.beginPath(); ctx.arc(x,y,7,0,Math.PI*2); ctx.stroke(); }

function camera(){
  const cp=Math.cos(pitch), sp=Math.sin(pitch), sy=Math.sin(yaw), cy=Math.cos(yaw);
  const back=[sy*cp, cy*cp, sp];
  const eye=add(target, scalev(back, distance));
  const forward=norm(sub(target, eye));
  let right=norm(cross(forward, [0,0,1]));
  if(len(right)<1e-6) right=[1,0,0];
  const up=norm(cross(right, forward));
  return {eye, forward, right, up};
}
function perspective(fovy, aspect, near, far){
  const f=1/Math.tan(fovy/2), nf=1/(near-far);
  return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0];
}
function lookAt(eye, center, up){
  const f=norm(sub(center, eye)), s=norm(cross(f, up)), u=cross(s, f);
  return [s[0],u[0],-f[0],0, s[1],u[1],-f[1],0, s[2],u[2],-f[2],0, -dot(s,eye),-dot(u,eye),dot(f,eye),1];
}
function mul4(a,b){ const r=new Array(16).fill(0); for(let c=0;c<4;c++) for(let row=0;row<4;row++) for(let k=0;k<4;k++) r[c*4+row]+=a[k*4+row]*b[c*4+k]; return r; }
function transform4(m,v){ return [m[0]*v[0]+m[4]*v[1]+m[8]*v[2]+m[12]*v[3], m[1]*v[0]+m[5]*v[1]+m[9]*v[2]+m[13]*v[3], m[2]*v[0]+m[6]*v[1]+m[10]*v[2]+m[14]*v[3], m[3]*v[0]+m[7]*v[1]+m[11]*v[2]+m[15]*v[3]]; }
function add(a,b){ return [a[0]+b[0],a[1]+b[1],a[2]+b[2]]; } function sub(a,b){ return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]; }
function scalev(a,s){ return [a[0]*s,a[1]*s,a[2]*s]; } function dot(a,b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function cross(a,b){ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function len(a){ return Math.sqrt(dot(a,a)); } function norm(a){ const l=len(a); return l>1e-9 ? scalev(a,1/l) : [0,0,0]; }
function clamp(v,a,b){ return Math.max(a, Math.min(b, v)); }
render();
new QWebChannel(qt.webChannelTransport, channel => {
  bridge = channel.objects.bridge;
  if(bridge) bridge.log("__STABLE_VIEW_READY__");
});
</script>
</body>
</html>
"""
