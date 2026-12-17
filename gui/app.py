import sys
import os
import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QComboBox, QTextEdit,
    QGroupBox, QSizePolicy, QMessageBox, QStatusBar, QDoubleSpinBox
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LicensePlatePipeline
from src.io_utils import imread_unicode, imwrite_unicode


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ALPR — Распознавание автомобильных номеров")
        self.resize(1400, 800)

        self.pipeline = LicensePlatePipeline(
            detection_method="auto",
            recognition_mode="split",
            pad_x_ratio=0.20,
            pad_y_ratio=0.10,
            top_k=10,
        )

        self.last_vis = None
        self.last_img = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Левая часть: картинка
        left = QVBoxLayout()
        self.image_label = QLabel("Загрузите изображение")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setStyleSheet("background-color: #222; color: #aaa; border: 1px solid #555;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.image_label, stretch=1)

        self.status_label = QLabel("Готово")
        self.status_label.setStyleSheet("color: #555; padding: 4px;")
        left.addWidget(self.status_label)

        main_layout.addLayout(left, stretch=3)

        # Правая часть: управление
        right = QVBoxLayout()
        right.setSpacing(10)

        # Источник
        src_group = QGroupBox("Источник")
        src_layout = QVBoxLayout(src_group)

        self.btn_open_image = QPushButton("📷  Открыть изображение")
        self.btn_open_image.clicked.connect(self.open_image)
        src_layout.addWidget(self.btn_open_image)

        right.addWidget(src_group)

        # Параметры
        params_group = QGroupBox("Параметры")
        params_layout = QVBoxLayout(params_group)

        params_layout.addWidget(QLabel("Метод детекции:"))
        self.method_box = QComboBox()
        self.method_box.addItems(["auto", "morph", "hsv", "haar"])
        self.method_box.currentTextChanged.connect(self.on_method_changed)
        params_layout.addWidget(self.method_box)

        params_layout.addWidget(QLabel("Режим распознавания:"))
        self.mode_box = QComboBox()
        self.mode_box.addItems(["split", "whole"])
        self.mode_box.currentTextChanged.connect(self.on_mode_changed)
        params_layout.addWidget(self.mode_box)

        params_layout.addWidget(QLabel("Расширение bbox (X):"))
        self.pad_x_spin = QDoubleSpinBox()
        self.pad_x_spin.setRange(0.0, 0.6)
        self.pad_x_spin.setSingleStep(0.05)
        self.pad_x_spin.setValue(0.20)
        self.pad_x_spin.valueChanged.connect(self.on_pad_changed)
        params_layout.addWidget(self.pad_x_spin)

        right.addWidget(params_group)

        # Действия
        action_group = QGroupBox("Действия")
        action_layout = QVBoxLayout(action_group)

        self.btn_save = QPushButton("💾  Сохранить результат")
        self.btn_save.clicked.connect(self.save_result)
        action_layout.addWidget(self.btn_save)

        self.btn_clear_log = QPushButton("🗑  Очистить лог")
        self.btn_clear_log.clicked.connect(self.clear_log)
        action_layout.addWidget(self.btn_clear_log)

        right.addWidget(action_group)

        # Лог
        log_group = QGroupBox("Распознанные номера")
        log_layout = QVBoxLayout(log_group)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 10))
        log_layout.addWidget(self.log)

        right.addWidget(log_group, stretch=1)

        main_layout.addLayout(right, stretch=1)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Готово к работе")

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть изображение", "data/input",
            "Изображения (*.jpg *.jpeg *.png *.bmp *.webp);;Все файлы (*)")
        if not path:
            return

        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, "Ошибка", f"Не удалось открыть: {path}")
            return

        self.last_img = img.copy()
        self.process_and_update(img, os.path.basename(path))

    def process_and_update(self, img, source_name):
        self.status_label.setText(f"Обработка: {source_name}...")
        QApplication.processEvents()

        vis, results = self.pipeline.process_and_draw(img)
        self.last_vis = vis

        self.show_image(vis)
        self.log_results(results, source=source_name)

        if not results:
            self.status_label.setText(f"Обработано: {source_name} | номера не найдены")
        else:
            valid = sum(1 for r in results if r["valid"])
            self.status_label.setText(
                f"Обработано: {source_name} | найдено: {len(results)} (валидных: {valid})")

    def save_result(self):
        if self.last_vis is None:
            QMessageBox.information(self, "Сохранение", "Сначала обработайте изображение")
            return

        os.makedirs("data/output", exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "data/output/result.jpg",
            "Изображения (*.jpg *.png)")
        if not path:
            return

        if imwrite_unicode(path, self.last_vis):
            self.statusBar().showMessage(f"Сохранено: {path}", 3000)

    def clear_log(self):
        self.log.clear()

    def show_image(self, img_bgr):
        if img_bgr is None:
            return
        h, w = img_bgr.shape[:2]
        label_size = self.image_label.size()
        max_w = max(200, label_size.width() - 4)
        max_h = max(200, label_size.height() - 4)
        scale = min(max_w / w, max_h / h, 1.0)
        new_w, new_h = int(w * scale), int(h * scale)
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        self.image_label.setPixmap(QPixmap.fromImage(qimg))

    def log_results(self, results, source=""):
        if source:
            self.log.append(f"<b>=== {source} ===</b>")
        if not results:
            self.log.append(
                "<span style='color:#c00; font-weight:bold;'>"
                "🚫 Номерные знаки не обнаружены</span>")
            return
        valid_count = sum(1 for r in results if r["valid"])
        self.log.append(
            f"<span style='color:#080;'>"
            f"Найдено: <b>{len(results)}</b> (валидных: {valid_count})</span>")
        for i, r in enumerate(results):
            color = "#0a0" if r["valid"] else "#c60"
            self.log.append(
                f"<span style='color:{color}'>"
                f"#{i}: <b>{r['display']}</b> "
                f"(confidence={r['confidence']:.2f})</span>")
            self.log.append(f"   <span style='color:#888'>{r['notes']}</span>")
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())

    def on_method_changed(self, method):
        self.pipeline.detection_method = method
        self.statusBar().showMessage(f"Метод детекции: {method}", 2000)
        if self.last_img is not None:
            self.process_and_update(self.last_img, "Пересчёт...")

    def on_mode_changed(self, mode):
        self.pipeline.recognition_mode = mode
        self.statusBar().showMessage(f"Режим распознавания: {mode}", 2000)
        if self.last_img is not None:
            self.process_and_update(self.last_img, "Пересчёт...")

    def on_pad_changed(self, value):
        self.pipeline.pad_x_ratio = float(value)
        self.statusBar().showMessage(f"pad_x_ratio = {value:.2f}", 2000)
        if self.last_img is not None:
            self.process_and_update(self.last_img, "Пересчёт...")


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()