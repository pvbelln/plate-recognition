from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.onnx_pipeline import (
    DEFAULT_DET_ONNX,
    DEFAULT_REC_META,
    DEFAULT_REC_ONNX,
    OnnxLicensePlatePipeline,
    PlateResult,
    imread_unicode,
    imwrite_unicode,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images_from_dir(root_dir: Path) -> list[Path]:
    """Recursively collect all supported image files inside a directory and its subdirectories."""
    found: list[Path] = []
    for p in root_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            found.append(p)
    found.sort(key=lambda x: str(x.relative_to(root_dir)).lower())
    return found


def bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class ImageCanvas(QLabel):
    """Aspect-ratio preserving image viewer."""

    def __init__(self, placeholder: str = "点击「打开图片 / 打开目录」或将图片/文件夹拖放到此处") -> None:
        super().__init__(placeholder)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(460, 340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            """
            QLabel {
                background-color: #16181d;
                color: #9aa4b2;
                border: 1px solid #2a2f3a;
                border-radius: 8px;
                font-size: 15px;
            }
            """
        )

    def set_bgr_image(self, bgr: np.ndarray | None) -> None:
        if bgr is None:
            self._pixmap = None
            self.setPixmap(QPixmap())
            self.setText("点击「打开图片 / 打开目录」或将图片/文件夹拖放到此处")
            return
        self._pixmap = bgr_to_qpixmap(bgr)
        self._update_scaled()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._pixmap is not None:
            self._update_scaled()

    def _update_scaled(self) -> None:
        if self._pixmap is None:
            return
        target_size = self.size()
        if target_size.width() <= 4 or target_size.height() <= 4:
            return
        scaled = self._pixmap.scaled(
            target_size.width() - 8,
            target_size.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class PipelineWorker(QThread):
    """Background worker for ONNX model loading, detection, rectification, and license plate OCR."""

    finished_ok = pyqtSignal(object, object, list, float)  # path, annotated_bgr, list[PlateResult], elapsed_ms
    failed = pyqtSignal(object, str)  # path, error_msg

    def __init__(
        self,
        pipeline_holder: list[OnnxLicensePlatePipeline | None],
        det_onnx: Path,
        rec_onnx: Path,
        rec_meta: Path,
        image_path: Path,
        image_bgr: np.ndarray,
        conf: float,
        imgsz: int,
    ) -> None:
        super().__init__()
        self._holder = pipeline_holder
        self._det_onnx = det_onnx
        self._rec_onnx = rec_onnx
        self._rec_meta = rec_meta
        self._image_path = image_path
        self._image_bgr = image_bgr
        self._conf = conf
        self._imgsz = imgsz

    def run(self) -> None:
        try:
            if self._holder[0] is None:
                self._holder[0] = OnnxLicensePlatePipeline(
                    det_onnx=self._det_onnx,
                    rec_onnx=self._rec_onnx,
                    rec_meta=self._rec_meta,
                )

            engine = self._holder[0]
            t0 = time.perf_counter()
            annotated, results = engine.run(
                self._image_bgr,
                conf=self._conf,
                imgsz=self._imgsz,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.finished_ok.emit(self._image_path, annotated, results, elapsed_ms)
        except Exception as exc:
            self.failed.emit(self._image_path, str(exc))


class PlateCard(QFrame):
    """Card displaying a cropped/rectified plate, recognized plate number, type, and copy action."""

    def __init__(self, index: int, result: PlateResult, on_copy) -> None:
        super().__init__()
        det = result.detection
        rec = result.recognition

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            """
            QFrame {
                background-color: #1f242d;
                border: 1px solid #303846;
                border-radius: 8px;
            }
            QLabel {
                border: none;
                background: transparent;
                color: #e6edf3;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        plate_text = rec.text if rec.text else f"车牌 #{index}"
        lbl_plate = QLabel(f"#{index}  {plate_text}")
        lbl_plate.setStyleSheet("font-weight: 700; font-size: 16px; color: #4ade80;")
        top_row.addWidget(lbl_plate)
        top_row.addStretch(1)

        if rec.text:
            btn_copy = QPushButton("复制")
            btn_copy.setFixedHeight(24)
            btn_copy.setStyleSheet(
                """
                QPushButton {
                    background-color: #2b3240;
                    color: #e6edf3;
                    border: 1px solid #3c4657;
                    border-radius: 4px;
                    padding: 2px 8px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    background-color: #3a4457;
                }
                """
            )
            btn_copy.clicked.connect(lambda: on_copy(rec.text))
            top_row.addWidget(btn_copy)
        layout.addLayout(top_row)

        crop_label = QLabel()
        crop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        crop_label.setFixedHeight(64)
        crop_label.setStyleSheet("background-color: #111419; border-radius: 4px; padding: 2px;")
        if det.crop is not None and det.crop.size > 0:
            pix = bgr_to_qpixmap(det.crop).scaled(
                240,
                58,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            crop_label.setPixmap(pix)
        layout.addWidget(crop_label)

        type_str = rec.plate_type if rec.plate_type else "未知类型"
        info = QLabel(f"类型：{type_str}   识别：{rec.confidence:.1%}   检测：{det.confidence:.1%}")
        info.setStyleSheet("font-size: 12px; color: #c9d1d9;")
        layout.addWidget(info)

        x1, y1, x2, y2 = det.bbox
        meta = QLabel(f"坐标：({x1}, {y1}) - ({x2}, {y2})   尺寸：{x2 - x1}×{y2 - y1}")
        meta.setStyleSheet("font-size: 11px; color: #8b949e;")
        layout.addWidget(meta)


class MainWindow(QMainWindow):
    def __init__(
        self,
        det_onnx: Path = DEFAULT_DET_ONNX,
        rec_onnx: Path = DEFAULT_REC_ONNX,
        rec_meta: Path = DEFAULT_REC_META,
    ) -> None:
        super().__init__()
        self.setWindowTitle("车牌检测与识别系统")
        self.resize(1440, 820)
        self.setAcceptDrops(True)

        self._det_onnx = det_onnx
        self._rec_onnx = rec_onnx
        self._rec_meta = rec_meta
        self._engine_holder: list[OnnxLicensePlatePipeline | None] = [None]
        self._worker: PipelineWorker | None = None

        # File list state: list of (full_path, display_label)
        self._file_entries: list[tuple[Path, str]] = []
        self._file_path_set: set[Path] = set()
        self._pending_path: Path | None = None

        self._current_path: Path | None = None
        self._original_bgr: np.ndarray | None = None
        self._annotated_bgr: np.ndarray | None = None
        self._results: list[PlateResult] = []

        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(10)

        # ---- Top Toolbar ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.btn_open = QPushButton("打开图片")
        self.btn_open.clicked.connect(self.open_image_dialog)
        toolbar.addWidget(self.btn_open)

        self.btn_open_dir = QPushButton("打开目录")
        self.btn_open_dir.clicked.connect(self.open_dir_dialog)
        toolbar.addWidget(self.btn_open_dir)

        self.btn_detect = QPushButton("重新识别")
        self.btn_detect.setEnabled(False)
        self.btn_detect.clicked.connect(self.run_pipeline)
        toolbar.addWidget(self.btn_detect)

        self.btn_save = QPushButton("保存结果图")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_result_dialog)
        toolbar.addWidget(self.btn_save)

        toolbar.addSpacing(12)

        toolbar.addWidget(QLabel("置信度:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        self.spin_conf.setFixedWidth(72)
        toolbar.addWidget(self.spin_conf)

        toolbar.addWidget(QLabel("推理尺寸:"))
        self.combo_imgsz = QComboBox()
        self.combo_imgsz.addItems(["640", "960", "1280"])
        self.combo_imgsz.setCurrentText("960")
        self.combo_imgsz.setFixedWidth(78)
        toolbar.addWidget(self.combo_imgsz)

        self.chk_show_boxes = QCheckBox("显示框选与车牌号")
        self.chk_show_boxes.setChecked(True)
        self.chk_show_boxes.toggled.connect(self._refresh_canvas)
        toolbar.addWidget(self.chk_show_boxes)

        toolbar.addStretch(1)

        self.lbl_file = QLabel("未选择文件")
        self.lbl_file.setStyleSheet("color: #9aa4b2; font-size: 12px;")
        toolbar.addWidget(self.lbl_file)

        root_layout.addLayout(toolbar)

        # ---- Main 3-Pane Splitter: Left (Files) | Center (Image + Boxes) | Right (Results) ----
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel: Directory / File List
        left_panel = QWidget()
        left_panel.setMinimumWidth(230)
        left_panel.setMaximumWidth(380)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(6)

        left_header = QHBoxLayout()
        self.lbl_file_count = QLabel("文件列表 (0)")
        self.lbl_file_count.setStyleSheet("font-size: 14px; font-weight: 600; color: #e6edf3;")
        left_header.addWidget(self.lbl_file_count)
        left_header.addStretch(1)

        self.btn_clear_list = QPushButton("清空")
        self.btn_clear_list.setFixedHeight(24)
        self.btn_clear_list.setEnabled(False)
        self.btn_clear_list.setStyleSheet(
            """
            QPushButton {
                background-color: #262c36;
                color: #c9d1d9;
                border: 1px solid #303846;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #363f4d; }
            QPushButton:disabled { color: #565e68; background-color: #1a1f27; }
            """
        )
        self.btn_clear_list.clicked.connect(self.clear_file_list)
        left_header.addWidget(self.btn_clear_list)
        left_layout.addLayout(left_header)

        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("搜索文件名或子目录...")
        self.edit_filter.setClearButtonEnabled(True)
        self.edit_filter.textChanged.connect(self._refresh_file_list_widget)
        left_layout.addWidget(self.edit_filter)

        self.file_list = QListWidget()
        self.file_list.setAlternatingRowColors(False)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.file_list.currentItemChanged.connect(self._on_file_item_changed)
        left_layout.addWidget(self.file_list, stretch=1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.btn_prev = QPushButton("上一张")
        self.btn_prev.setEnabled(False)
        self.btn_prev.clicked.connect(self.select_prev_image)
        self.btn_next = QPushButton("下一张")
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(self.select_next_image)
        nav_style = """
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #303846;
                border-radius: 5px;
                padding: 5px 10px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #30363d; }
            QPushButton:disabled { background-color: #16181d; color: #565e68; }
        """
        self.btn_prev.setStyleSheet(nav_style)
        self.btn_next.setStyleSheet(nav_style)
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        left_layout.addLayout(nav_row)

        splitter.addWidget(left_panel)

        # Center Panel: Original Image + Bounding Boxes
        self.canvas = ImageCanvas()
        splitter.addWidget(self.canvas)

        # Right Panel: Recognition Results
        right_panel = QWidget()
        right_panel.setMinimumWidth(310)
        right_panel.setMaximumWidth(420)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)

        self.lbl_summary = QLabel("识别结果：等待打开图片")
        self.lbl_summary.setStyleSheet("font-size: 14px; font-weight: 600; color: #e6edf3;")
        right_layout.addWidget(self.lbl_summary)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 4, 0)
        self.cards_layout.setSpacing(8)
        self.cards_layout.addStretch(1)
        scroll.setWidget(self.cards_container)
        right_layout.addWidget(scroll)

        splitter.addWidget(right_panel)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([270, 800, 350])
        root_layout.addWidget(splitter, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪：可点击「打开图片 / 打开目录」，或直接拖放图片/文件夹到窗口中")

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #111419;
                color: #e6edf3;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #2ea043;
            }
            QPushButton:disabled {
                background-color: #262c36;
                color: #6e7681;
            }
            QDoubleSpinBox, QComboBox, QLineEdit {
                background-color: #1f242d;
                border: 1px solid #303846;
                border-radius: 5px;
                padding: 4px 8px;
                color: #e6edf3;
            }
            QLineEdit:focus {
                border: 1px solid #388bfd;
            }
            QListWidget {
                background-color: #16181d;
                border: 1px solid #2a2f3a;
                border-radius: 8px;
                padding: 4px;
                outline: none;
            }
            QListWidget::item {
                padding: 6px 8px;
                border-radius: 5px;
                color: #c9d1d9;
            }
            QListWidget::item:hover {
                background-color: #21262d;
            }
            QListWidget::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
                font-weight: 600;
            }
            QSplitter::handle {
                background-color: #1f242d;
                width: 3px;
            }
            QStatusBar {
                background-color: #16181d;
                color: #9aa4b2;
                border-top: 1px solid #2a2f3a;
            }
            """
        )

    # ---- Drag & Drop (supports files AND directories recursively) ----
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.is_dir() or (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        entries: list[tuple[Path, str]] = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir():
                for img_p in collect_images_from_dir(p):
                    rel = f"{p.name}/{img_p.relative_to(p).as_posix()}"
                    entries.append((img_p, rel))
            elif p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                entries.append((p, p.name))

        if entries:
            self.add_files(entries, select_first_added=True)
        else:
            self.status_bar.showMessage("拖放内容中未找到支持的图片文件")

    # ---- File & Directory Open Dialogs ----
    def open_image_dialog(self) -> None:
        default_dir = Path("samples") if Path("samples").exists() else Path.cwd()
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择包含车牌的图片（可多选）",
            str(default_dir),
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp);;所有文件 (*.*)",
        )
        if file_paths:
            entries = [(Path(fp), Path(fp).name) for fp in file_paths]
            self.add_files(entries, select_first_added=True)

    def open_dir_dialog(self) -> None:
        default_dir = Path("samples") if Path("samples").exists() else Path.cwd()
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "选择图片目录（将递归包含所有子目录）",
            str(default_dir),
        )
        if not dir_path:
            return
        root = Path(dir_path)
        images = collect_images_from_dir(root)
        if not images:
            QMessageBox.information(self, "未找到图片", f"目录及其子目录中未找到支持的图片文件：\n{root}")
            return

        entries = [(p, p.relative_to(root).as_posix()) for p in images]
        self.add_files(entries, select_first_added=True, replace=True)
        self.status_bar.showMessage(f"已加载目录「{root.name}」：共 {len(images)} 张图片（含子目录）")

    # ---- File List Management ----
    def add_files(
        self,
        entries: list[tuple[Path, str]],
        select_first_added: bool = True,
        replace: bool = False,
    ) -> None:
        if replace:
            self._file_entries.clear()
            self._file_path_set.clear()

        first_target: Path | None = None
        for path, label in entries:
            resolved = path.resolve()
            if first_target is None:
                first_target = resolved
            if resolved not in self._file_path_set:
                self._file_path_set.add(resolved)
                self._file_entries.append((resolved, label))

        self._refresh_file_list_widget(select_path=first_target if select_first_added else self._current_path)

    def clear_file_list(self) -> None:
        self._file_entries.clear()
        self._file_path_set.clear()
        self._pending_path = None
        self._current_path = None
        self._original_bgr = None
        self._annotated_bgr = None
        self._results = []

        self.edit_filter.blockSignals(True)
        self.edit_filter.clear()
        self.edit_filter.blockSignals(False)

        self.file_list.blockSignals(True)
        self.file_list.clear()
        self.file_list.blockSignals(False)

        self.lbl_file_count.setText("文件列表 (0)")
        self.lbl_file.setText("未选择文件")
        self.lbl_summary.setText("识别结果：等待打开图片")
        self.canvas.set_bgr_image(None)
        self._clear_cards()
        self.btn_clear_list.setEnabled(False)
        self.btn_detect.setEnabled(False)
        self.btn_save.setEnabled(False)
        self._update_nav_buttons()
        self.status_bar.showMessage("已清空文件列表")

    def _refresh_file_list_widget(self, select_path: Path | None = None) -> None:
        query = self.edit_filter.text().strip().lower()
        target_path = select_path if isinstance(select_path, Path) else self._current_path

        self.file_list.blockSignals(True)
        self.file_list.clear()

        matched_count = 0
        target_row = -1

        for path, label in self._file_entries:
            if query and query not in label.lower() and query not in path.name.lower():
                continue
            item = QListWidgetItem(label)
            item.setToolTip(str(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.file_list.addItem(item)
            if target_path is not None and path == target_path:
                target_row = matched_count
            matched_count += 1

        self.file_list.blockSignals(False)

        total = len(self._file_entries)
        if query:
            self.lbl_file_count.setText(f"文件列表 ({matched_count}/{total})")
        else:
            self.lbl_file_count.setText(f"文件列表 ({total})")
        self.btn_clear_list.setEnabled(total > 0)

        if target_row >= 0:
            self.file_list.setCurrentRow(target_row)
            # If current_path wasn't loaded yet, trigger load
            if self._current_path != target_path:
                self.load_image(target_path)
        elif matched_count > 0 and self._current_path is None:
            self.file_list.setCurrentRow(0)

        self._update_nav_buttons()

    def _on_file_item_changed(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        self._update_nav_buttons()
        if current is None:
            return
        path = current.data(Qt.ItemDataRole.UserRole)
        if isinstance(path, Path):
            self.load_image(path)

    def select_prev_image(self) -> None:
        row = self.file_list.currentRow()
        if row > 0:
            self.file_list.setCurrentRow(row - 1)

    def select_next_image(self) -> None:
        row = self.file_list.currentRow()
        if 0 <= row < self.file_list.count() - 1:
            self.file_list.setCurrentRow(row + 1)

    def _update_nav_buttons(self) -> None:
        count = self.file_list.count()
        row = self.file_list.currentRow()
        self.btn_prev.setEnabled(count > 0 and row > 0)
        self.btn_next.setEnabled(count > 0 and 0 <= row < count - 1)

    # ---- Image Loading & Pipeline Execution ----
    def load_image(self, path: Path) -> None:
        # If a worker is currently busy, queue the latest requested path so rapid clicks stay smooth
        if self._worker is not None and self._worker.isRunning():
            self._pending_path = path
            self.status_bar.showMessage(f"正在切换至：{path.name} ...")
            return

        try:
            image = imread_unicode(path)
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", f"无法打开图片：\n{path}\n\n{exc}")
            return

        self._pending_path = None
        self._current_path = path
        self._original_bgr = image
        self._annotated_bgr = None
        self._results = []

        h, w = image.shape[:2]
        self.lbl_file.setText(f"{path.name} ({w}×{h})")
        self.lbl_file.setToolTip(str(path))
        self.canvas.set_bgr_image(image)
        self.btn_detect.setEnabled(True)
        self.btn_save.setEnabled(False)
        self._clear_cards()
        self.run_pipeline()

    def run_pipeline(self) -> None:
        if self._original_bgr is None or self._current_path is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return

        self._set_busy(True)
        if self._engine_holder[0] is None:
            self.status_bar.showMessage("首次运行：正在加载检测、矫正与识别模型...")
        else:
            self.status_bar.showMessage(f"正在检测并识别：{self._current_path.name} ...")

        self._worker = PipelineWorker(
            pipeline_holder=self._engine_holder,
            det_onnx=self._det_onnx,
            rec_onnx=self._rec_onnx,
            rec_meta=self._rec_meta,
            image_path=self._current_path,
            image_bgr=self._original_bgr,
            conf=float(self.spin_conf.value()),
            imgsz=int(self.combo_imgsz.currentText()),
        )
        self._worker.finished_ok.connect(self._on_pipeline_success)
        self._worker.failed.connect(self._on_pipeline_failed)
        self._worker.start()

    def _on_pipeline_success(
        self,
        img_path: Path,
        annotated: np.ndarray,
        results: list[PlateResult],
        elapsed_ms: float,
    ) -> None:
        self._set_busy(False)

        # If user switched to another file while this inference was running, immediately process the latest one
        if self._pending_path is not None:
            next_path = self._pending_path
            self._pending_path = None
            self.load_image(next_path)
            return

        if img_path != self._current_path:
            return

        self._annotated_bgr = annotated
        self._results = results
        self.btn_save.setEnabled(True)

        self._refresh_canvas()
        self._populate_cards(results)
        self.lbl_summary.setText(f"识别结果：{len(results)} 块车牌（{elapsed_ms:.0f} ms）")
        plates_str = "、".join(r.recognition.text for r in results if r.recognition.text)
        msg = f"完成 [{img_path.name}]：共识别 {len(results)} 块车牌（{elapsed_ms:.1f} ms）"
        if plates_str:
            msg += f"  |  {plates_str}"
        self.status_bar.showMessage(msg)

    def _on_pipeline_failed(self, _img_path: Path, error_msg: str) -> None:
        self._set_busy(False)
        if self._pending_path is not None:
            next_path = self._pending_path
            self._pending_path = None
            self.load_image(next_path)
            return
        self.status_bar.showMessage("识别失败")
        QMessageBox.critical(self, "识别错误", f"车牌检测/识别过程出错：\n{error_msg}")

    def _set_busy(self, busy: bool) -> None:
        self.btn_detect.setEnabled((not busy) and self._original_bgr is not None)
        self.btn_save.setEnabled((not busy) and self._annotated_bgr is not None)
        self.spin_conf.setEnabled(not busy)
        self.combo_imgsz.setEnabled(not busy)

    def _refresh_canvas(self) -> None:
        if self.chk_show_boxes.isChecked() and self._annotated_bgr is not None:
            self.canvas.set_bgr_image(self._annotated_bgr)
        elif self._original_bgr is not None:
            self.canvas.set_bgr_image(self._original_bgr)

    def _clear_cards(self) -> None:
        while self.cards_layout.count() > 1:
            item = self.cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _copy_plate_text(self, text: str) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.status_bar.showMessage(f"已复制车牌号：{text}")

    def _populate_cards(self, results: list[PlateResult]) -> None:
        self._clear_cards()
        if not results:
            empty = QLabel("未检测到车牌，可尝试调低置信度阈值或提高推理尺寸。")
            empty.setWordWrap(True)
            empty.setStyleSheet("color: #9aa4b2; padding: 12px 4px;")
            self.cards_layout.insertWidget(0, empty)
            return

        for idx, res in enumerate(results, start=1):
            self.cards_layout.insertWidget(idx - 1, PlateCard(idx, res, self._copy_plate_text))

    def save_result_dialog(self) -> None:
        if self._annotated_bgr is None:
            return
        default_name = f"{self._current_path.stem}_recognized.jpg" if self._current_path else "result_recognized.jpg"
        default_dir = Path("outputs") if Path("outputs").exists() else Path.cwd()
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存识别结果图",
            str(default_dir / default_name),
            "JPEG 图片 (*.jpg);;PNG 图片 (*.png);;BMP 图片 (*.bmp)",
        )
        if not out_path:
            return
        try:
            imwrite_unicode(out_path, self._annotated_bgr)
            self.status_bar.showMessage(f"已保存至：{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"保存图片出错：\n{exc}")


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--self-test":
        img_path = Path(sys.argv[2])
        pipeline = OnnxLicensePlatePipeline()
        img = imread_unicode(img_path)
        t0 = time.perf_counter()
        _, results = pipeline.run(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_line = f"[{img_path.name}] {len(results)} plate(s) in {elapsed_ms:.0f} ms: " + ", ".join(
            f"{r.recognition.text}({r.recognition.plate_type},{r.recognition.confidence:.2f})" for r in results
        )
        if len(sys.argv) >= 4:
            Path(sys.argv[3]).write_text(out_line, encoding="utf-8")
        print(out_line)
        return

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
