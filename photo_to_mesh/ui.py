"""Optional PySide6 desktop front end; all processing remains local."""
from __future__ import annotations

import os
import tempfile
import threading

import numpy as np
from PySide6.QtCore import QObject, QPointF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout,
    QLabel, QListWidget, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QSplitter, QTextEdit, QVBoxLayout, QWidget)

from .config import QualityPreset, ReconstructionSettings
from .export import export_model
from .import_tools import import_images
from .logging_utils import EventBus, EventType
from .reconstruction.pipeline import run_reconstruction


class MeshView(QWidget):
    """Small software wireframe preview. Drag to orbit; wheel to zoom."""
    def __init__(self):
        super().__init__()
        self.mesh = None
        self.yaw, self.pitch, self.zoom = 0.4, -0.3, 1.0
        self.last = None
        self.setMinimumSize(350, 300)

    def set_mesh(self, mesh):
        self.mesh = mesh
        self.update()

    def mousePressEvent(self, event):
        self.last = event.position()

    def mouseMoveEvent(self, event):
        if self.last is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.position() - self.last
            self.yaw += delta.x() * .01
            self.pitch += delta.y() * .01
            self.last = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        self.last = None

    def wheelEvent(self, event):
        self.zoom = max(.1, min(10, self.zoom * (1.15 if event.angleDelta().y() > 0 else 1 / 1.15)))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#161c25"))
        if self.mesh is None or len(self.mesh.vertices) == 0:
            painter.setPen(QColor("#b0bbc9"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Your mesh preview will appear here")
            return
        verts = np.asarray(self.mesh.vertices, dtype=float)
        center = (verts.max(axis=0) + verts.min(axis=0)) / 2
        scale = np.max(np.ptp(verts, axis=0)) or 1
        v = (verts - center) / scale
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cx, sx = np.cos(self.pitch), np.sin(self.pitch)
        rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        v = v @ (rot_x @ rot_y).T
        factor = min(self.width(), self.height()) * .75 * self.zoom
        pts = np.column_stack((self.width()/2 + v[:, 0]*factor, self.height()/2 - v[:, 1]*factor))
        faces = np.asarray(self.mesh.faces)
        step = max(1, int(np.ceil(len(faces) / 12000)))
        painter.setPen(QPen(QColor("#7dc8c1"), .8))
        for face in faces[::step]:
            painter.drawPolygon(QPolygonF([QPointF(float(pts[i, 0]), float(pts[i, 1])) for i in face]))
        painter.setPen(QColor("#b0bbc9"))
        painter.drawText(12, 22, "Drag to orbit  •  Scroll to zoom  •  Wireframe preview")


class Worker(QObject):
    progress = Signal(int)
    message = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, paths, quality, cancel):
        super().__init__()
        self.paths, self.quality, self.cancel = paths, quality, cancel

    def run(self):
        try:
            bus = EventBus()
            def receive(event):
                if event.type == EventType.PROGRESS:
                    self.progress.emit(int(event.progress * 100))
                elif event.type in (EventType.LOG, EventType.ERROR, EventType.STAGE):
                    self.message.emit(event.message)
            bus.subscribe(receive)
            images = import_images(self.paths, bus=bus)
            if not images.records or any(r.load_error for r in images):
                raise ValueError("No readable images found, or an image could not be read.")
            settings = ReconstructionSettings.from_preset(QualityPreset(self.quality))
            with tempfile.TemporaryDirectory(prefix="photo-to-mesh-") as work:
                result = run_reconstruction(images, settings, work, bus=bus,
                                            is_cancelled=self.cancel.is_set)
            if result.mesh is None:
                raise RuntimeError("No mesh produced. Try more overlapping, well-lit photos.")
            self.message.emit(f"Registered {len(result.cameras)} of {len(images)} images.")
            if len(images) == 1:
                self.message.emit("A single image creates a flat billboard, not reconstructed 3D.")
            self.completed.emit(result.mesh)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photo to Mesh")
        self.resize(1100, 700)
        self.paths = []
        self.mesh = None
        self.thread = None
        self.cancel = threading.Event()
        left = QWidget()
        panel = QVBoxLayout(left)
        title = QLabel("<h2>Photo to Mesh</h2><p>Reconstruct locally from overlapping photos.</p>")
        panel.addWidget(title)
        add = QPushButton("Add images")
        add.clicked.connect(self.add_images)
        panel.addWidget(add)
        self.list = QListWidget()
        panel.addWidget(self.list, 1)
        self.quality = QComboBox()
        self.quality.addItems([p.value for p in QualityPreset])
        panel.addWidget(QLabel("Quality preset"))
        panel.addWidget(self.quality)
        row = QHBoxLayout()
        self.run_button = QPushButton("Reconstruct")
        self.run_button.clicked.connect(self.start)
        row.addWidget(self.run_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel.set)
        row.addWidget(self.cancel_button)
        panel.addLayout(row)
        self.progress = QProgressBar()
        panel.addWidget(self.progress)
        self.save_button = QPushButton("Export mesh")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        panel.addWidget(self.save_button)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        panel.addWidget(self.log)
        self.view = MeshView()
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.view)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

    def add_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select photos", "", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)")
        for path in paths:
            if path not in self.paths:
                self.paths.append(path)
                self.list.addItem(os.path.basename(path))

    def start(self):
        if not self.paths:
            QMessageBox.warning(self, "No images", "Add one or more photos first.")
            return
        self.cancel.clear()
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.thread = QThread(self)
        self.worker = Worker(list(self.paths), self.quality.currentText(), self.cancel)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.message.connect(self.log.append)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.completed.connect(self.show_mesh)
        self.worker.failed.connect(self.log.append)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.on_finished)
        self.thread.start()

    def on_finished(self):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.thread.deleteLater()
        self.thread = None

    def show_mesh(self, mesh):
        self.mesh = mesh
        self.view.set_mesh(mesh)
        self.save_button.setEnabled(True)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export mesh", "model.ply", "Meshes (*.ply *.obj *.stl *.glb *.gltf *.fbx)")
        if not path:
            return
        try:
            export_model(self.mesh, os.path.splitext(path)[1], path)
            self.log.append(f"Saved {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def closeEvent(self, event):
        if self.thread is not None and self.thread.isRunning():
            QMessageBox.information(self, "Reconstruction running", "Cancel the reconstruction and wait for it to finish before closing.")
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
