import numpy as np
from PIL import Image
import os
import cv2

from PyQt5.QtWidgets import (
    QWidget,
    QPushButton,
    QLabel,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QMessageBox,
    QTextEdit,
    QSplitter,
    QFrame,
    QProgressBar
)

from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from UI.Engine import InferenceEngine

DEFAULT_MODEL_NAME = "first_model.joblib"


class AnalysisThread(QThread):
    result_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    log_message = pyqtSignal(str)

    def __init__(self, engine, tested_image, template_image):
        super().__init__()

        self.engine = engine
        self.tested_image = tested_image
        self.template_image = template_image

    def run(self):
        try:
            result, times = self.engine.analyze_image(
                self.tested_image,
                self.template_image,
                self.log_message.emit
            )

            with open("output.txt", "w", encoding="utf-8") as file:
                for key, value in times.items():
                    file.write(f"{key}: {value}\n")

            self.log_message.emit("Аналіз успішно завершено")
            self.result_ready.emit(result)

        except Exception as e:
            self.log_message.emit(f"Помилка: {str(e)}")
            self.error_occurred.emit(str(e))

# MAIN WINDOW
class App(QWidget):

    def __init__(self):

        super().__init__()

        # ==================== WINDOW ====================

        self.setWindowTitle("DefectDetector")
        self.resize(1400, 800)

        # ==================== VARIABLES ====================

        self.tested_image = None
        self.template_image = None
        self.pred_image = None
        self.current_file_path = None

        self.tested_image_info = {}
        self.template_image_info = {}

        self.model_info = {}
        self.model_path = None

        # ==================== BUTTONS ====================

        self.load_button = QPushButton("Завантажити файл")
        self.model_button = QPushButton("Вибрати модель (joblib)")
        self.analyze_button = QPushButton("Запуск аналізу")
        self.save_button = QPushButton("Зберегти файл")

        self.load_button.setMinimumHeight(50)
        self.analyze_button.setMinimumHeight(50)
        self.save_button.setMinimumHeight(50)

        self.model_button.setMinimumHeight(40)
        self.model_button.setMaximumWidth(450)

        self.load_button.setStyleSheet("""
                    font-size: 18px;
                    font-weight: bold;
                """)

        self.model_button.setStyleSheet("""
                    font-size: 18px;
                    font-weight: bold;
                """)

        self.analyze_button.setStyleSheet("""
                    font-size: 18px;
                    font-weight: bold;
                """)

        self.save_button.setStyleSheet("""
                    font-size: 18px;
                    font-weight: bold;
                """)

        self.load_button.clicked.connect(self.load_file)
        self.model_button.clicked.connect(self.load_model)
        self.analyze_button.clicked.connect(self.analyze_image)
        self.save_button.clicked.connect(self.save_file)

        # ==================== IMAGE VIEWER ====================

        self.slice_label = QLabel("Рисунки")
        self.slice_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slice_label.setStyleSheet("""
                    font-size: 32px;
                    font-weight: bold;
                    padding: 10px;
                """)

        self.figure = Figure(figsize=(6, 6))
        self.figure.patch.set_alpha(0)

        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background: transparent;")

        self.canvas_frame = QFrame()
        self.canvas_frame.setObjectName("canvasFrame")
        self.canvas_frame.setStyleSheet("""
                    #canvasFrame {
                        background-color: #F0E7E7;
                        border-radius: 20px;
                    }
                """)

        frame_layout = QVBoxLayout(self.canvas_frame)
        frame_layout.setContentsMargins(12, 12, 12, 12)
        frame_layout.addWidget(self.canvas)

        # ==================== PROGRESS BAR ====================

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(12)

        self.progress_bar.setStyleSheet("""
                    QProgressBar {
                        border: none;
                        background-color: #E5DADA;
                        border-radius: 6px;
                    }

                    QProgressBar::chunk {
                        background-color: #E5A000;
                        border-radius: 6px;
                    }
                """)

        # ==================== LOG ====================

        self.log_title = QLabel("Журнал роботи")
        self.log_title.setStyleSheet("font-size: 20px;")

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(120)
        self.log_box.setMaximumHeight(160)
        self.log_box.setStyleSheet("""
            QTextEdit {
                background-color: white;
                border: 2px solid #D6DBDF;
                border-radius: 12px;
                padding: 8px;
                font-size: 13px;
            }
        """)

        self.engine = InferenceEngine(self.add_log)

        # ==================== FILE PATH ====================

        self.path_label = QLabel("Файл не обрано")
        self.path_label.setStyleSheet("""
                    background-color: #F0E7E7;
                    border-radius: 20px;
                    padding: 6px 16px;
                    font-size: 16px;
                """)

        # ==================== GENERAL INFORMATION ====================

        self.info_title = QLabel("Додаткова Інформація")
        self.info_title.setStyleSheet("font-size: 24px;")

        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)
        self.info_box.setStyleSheet("""
                    QTextEdit {
                        background-color: white;
                        border: 2px solid #D6DBDF;
                        border-radius: 12px;
                        padding: 8px;
                    }
                """)

        # ==================== MODEL INFORMATION ====================

        self.model_frame = QFrame()
        self.model_frame.setObjectName("modelFrame")
        self.model_frame.setStyleSheet("""
                    #modelFrame {
                        background-color: white;
                        border: 2px solid #D6DBDF;
                        border-radius: 12px;
                    }
                """)

        self.model_title = QLabel("Модель")
        self.model_title.setStyleSheet("font-size: 24px; border: none;")

        self.model_info_box = QTextEdit()
        self.model_info_box.setReadOnly(True)
        self.model_info_box.setMinimumHeight(130)
        self.model_info_box.setMaximumHeight(300)
        self.model_info_box.setStyleSheet("""
                    QTextEdit {
                        background-color: white;
                        border: none;
                    }
                """)

        model_layout = QVBoxLayout(self.model_frame)
        model_layout.setContentsMargins(12, 12, 12, 12)
        model_layout.addWidget(self.model_title)
        model_layout.addWidget(self.model_info_box)
        model_layout.addWidget(
            self.model_button,
            alignment=Qt.AlignmentFlag.AlignHCenter
        )

        # ==================== DESCRIPTION ====================

        self.description_frame = QFrame()
        self.description_frame.setObjectName("descriptionFrame")
        self.description_frame.setStyleSheet("""
                    #descriptionFrame {
                        background-color: white;
                        border: 2px solid #D6DBDF;
                        border-radius: 12px;
                    }
                """)

        self.description_box = QTextEdit()
        self.description_box.setReadOnly(True)
        self.description_box.setMinimumHeight(110)
        self.description_box.setMaximumHeight(150)
        self.description_box.setStyleSheet("""
                    QTextEdit {
                        background-color: white;
                        border: none;
                    }
                """)

        self.description_box.setHtml("""
                    <div style="font-size: 16px; color: #34495E;">
                        <p>
                            <span style="color: #E5A000; font-size: 16px;">&#9888;</span>
                            <b style="color: #B9770E;">Увага!</b>
                        </p>
                        <p>
                            Для виконання аналізу необхідно завантажити тестове зображення.
                            У тій самій папці має знаходитися відповідне шаблонне зображення
                            з назвою <b>(назва)_clear</b>.
                        </p>
                    </div>
                """)

        description_layout = QVBoxLayout(self.description_frame)
        description_layout.setContentsMargins(12, 12, 12, 12)
        description_layout.addWidget(self.description_box)

        # ==================== LEFT PANEL LAYOUT ====================

        image_layout = QVBoxLayout()
        image_layout.addWidget(self.slice_label)
        image_layout.addWidget(self.canvas_frame, 1)
        image_layout.addWidget(self.progress_bar)
        image_layout.addWidget(self.path_label)

        image_layout.addWidget(self.log_title)
        image_layout.addWidget(self.log_box)

        image_widget = QWidget()
        image_widget.setLayout(image_layout)

        # ==================== RIGHT PANEL LAYOUT ====================

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.info_title)
        right_layout.addWidget(self.info_box, 1)
        right_layout.addWidget(self.model_frame)
        right_layout.addWidget(self.load_button)
        right_layout.addWidget(self.description_frame)
        right_layout.addWidget(self.analyze_button)
        right_layout.addWidget(self.save_button)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        right_widget.setMinimumWidth(320)

        # ==================== MAIN LAYOUT ====================

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(image_widget)
        splitter.addWidget(right_widget)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1000, 400])

        main_layout = QHBoxLayout()
        main_layout.addWidget(splitter)

        self.setLayout(main_layout)

        # ==================== INITIALIZATION ====================

        self.show_model_info()

        QTimer.singleShot(0, self.load_default_model)

    def load_file(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Виберіть зображення",
            "",
            "Зображення (*.jpg *.png)")

        if not file_path:
            return

        self.current_file_path = file_path
        self.path_label.setText(file_path)

        file_name = os.path.basename(file_path)
        name_only, ext = os.path.splitext(file_name)

        template_path = os.path.join(
            os.path.dirname(file_path),
            f"{name_only}_clear{ext}"
        )

        if not os.path.exists(template_path):
            QMessageBox.warning(
                self,
                "Помилка",
                f"Не знайдено шаблонне зображення:\n{template_path}")
            return

        self.tested_image = np.array(Image.open(file_path))
        self.template_image = np.array(Image.open(template_path))

        self.pred_image = None

        self.show_images()

        # Інформація про тестове зображення
        self.tested_image_info = {
            "Name": name_only,
            "Type": ext[1:].upper(),
            "Resolution": f"{self.tested_image.shape[1]}x{self.tested_image.shape[0]}",
            "Size": f"{round(os.path.getsize(file_path) / 1024, 1)} КБ"}

        # Інформація про шаблон
        self.template_image_info = {
            "Name": name_only + "_clear",
            "Type": ext[1:].upper(),
            "Resolution": f"{self.template_image.shape[1]}x{self.template_image.shape[0]}",
            "Size": f"{round(os.path.getsize(template_path) / 1024, 1)} КБ"}

        self.show_info()

    def show_images(self):
        self.figure.clear()
        ax1, ax2 = self.figure.subplots(1, 2)

        # Ліворуч — тестове зображення або результат аналізу
        if self.pred_image is not None:
            ax1.imshow(cv2.cvtColor(self.pred_image, cv2.COLOR_BGR2RGB))
            ax1.set_title("Результат аналізу")
        else:
            ax1.imshow(self.tested_image, cmap="gray")
            ax1.set_title("Тестове зображення")

        # Праворуч — шаблон
        ax2.imshow(self.template_image, cmap="gray")
        ax2.set_title("Шаблонне зображення")

        ax1.axis("off")
        ax2.axis("off")

        self.figure.tight_layout()
        self.canvas.draw()

    # Діалогове вікно вибору моделі
    def load_model(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Виберіть модель",
            "",
            "Joblib модель (*.joblib *.pkl *.jl)"
        )

        if not file_path:
            return

        try:
            self.set_model(file_path)

        except Exception as e:
            QMessageBox.critical(
                self,
                "Помилка завантаження",
                str(e)
            )

    def set_model(self, file_path):

        self.engine.set_model(file_path)

        self.model_path = file_path

        self.model_info = {
            "Name": os.path.basename(file_path),
            "Size": self._format_size(os.path.getsize(file_path)),
            "Features": self.engine.model.n_features_in_,
            "Classes": self.engine.model.classes_,
            "Metrics": self.engine.metrics
        }

        self.show_model_info()

        self.add_log(f"Активна модель: {os.path.basename(file_path)}")

        return True

    def load_default_model(self):
        """Завантажує model.joblib зі спільної з програмою папки, якщо файл існує."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        default_path = os.path.join(base_dir, DEFAULT_MODEL_NAME)

        if os.path.isfile(default_path):
            self.set_model(default_path)

    def show_model_info(self):
        if not self.model_info:
            self.model_info_box.setHtml(
                "<div style='color:#7B7D7D; font-size:16px;'>Модель не обрана</div>"
            )
            return

        fields = {
            "Name": "Назва",
            "Size": "Розмір",
            "Features": "Кількість ознак (64 необхідно)",
            "Classes": "Кількість класів"
        }

        html = ""

        for tag, label in fields.items():
            if self.model_info.get(tag) is not None:
                html += self._card(label, self.model_info[tag])

        html += """
                <div style="
                    color: #1B4F72;
                    font-size: 18px;
                    font-weight: bold;
                    margin-top: 12px;
                    margin-bottom: 8px;
                ">
                    Метрики точності
                </div>
            """

        metrics = self.model_info.get("Metrics", {})

        metric_names = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score"
        }

        if metrics:
            for key, label in metric_names.items():
                if key in metrics:
                    value = f"{metrics[key]:.2%}"
                    html += self._card(label, value)
        else:
            html += """
                    <div style="color:#7B7D7D; font-size:14px;">
                        Метрики для цієї моделі відсутні
                    </div>
                """

        self.model_info_box.setHtml(html)

    @staticmethod
    def _format_size(size_bytes):
        if size_bytes < 1024 * 1024:
            return f"{round(size_bytes / 1024, 1)} КБ"
        return f"{round(size_bytes / (1024 * 1024), 2)} МБ"

    def analyze_image(self):

        if self.tested_image is None:
            QMessageBox.warning(
                self,
                "Error",
                "Завантажте спочатку файл")
            return

        self.progress_bar.setValue(0)
        self.analyze_button.setEnabled(False)

        self.log_box.clear()

        self.analysis_thread = AnalysisThread(
            self.engine,
            self.tested_image,
            self.template_image
        )

        self.analysis_thread.result_ready.connect(self.analysis_finished)
        self.analysis_thread.error_occurred.connect(self.analysis_error)
        self.analysis_thread.log_message.connect(self.add_log)

        self.analysis_thread.start()

    def analysis_finished(self, result):
        self.pred_image = result
        self.show_images()

        self.progress_bar.setValue(100)
        self.analyze_button.setEnabled(True)

        QMessageBox.information(
            self,
            "Завершено",
            "Аналіз успішно завершено.")

        self.progress_bar.setValue(0)

    def analysis_error(self, error):
        self.progress_bar.setValue(0)
        self.analyze_button.setEnabled(True)

        QMessageBox.critical(
            self,
            "Помилка аналізу",
            error)

    @staticmethod
    def _card(label, value):
        return f"""
            <div style="
                background-color: #F4F6F7;
                border-radius: 8px;
                padding: 8px;
                margin-bottom: 8px;
                font-size: 16px;
            ">
                <b style="color:#1B4F72;">{label}:</b>
                <span style="color:#212F3D;">{value}</span>
            </div>
            """

    def show_info(self):
        html = ""

        images = {
            "Тестове зображення": self.tested_image_info,
            "Шаблонне зображення": self.template_image_info
        }

        fields = {
            "Name": "Назва файлу",
            "Resolution": "Роздільна здатність",
            "Type": "Тип",
            "Size": "Розмір"
        }

        for title, image_info in images.items():

            html += f"""
                <div style="
                    color: #1B4F72;
                    font-size: 22px;
                    font-weight: bold;
                    margin-bottom: 10px;
                    margin-top: 20px;
                ">
                    {title}
                </div>
            """

            for tag, label in fields.items():

                if image_info[tag] is not None:
                    html += f"""
                        <div style="
                            background-color: #F4F6F7;
                            border-radius: 8px;
                            padding: 8px;
                            margin-bottom: 8px;
                            font-size: 16px;
                        ">
                            <b style="color:#1B4F72;">{label}:</b>
                            <span style="color:#212F3D;">
                                {image_info[tag]}
                            </span>
                        </div>
                        """

        self.info_box.setHtml(html)

    def save_file(self):

        if self.pred_image is None:
            QMessageBox.warning(self, "Error", "Нічого зберігати!")
            self.add_log("Помилка: немає зображення для збереження")
            return

        output_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Зберегти зображення",
            "",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )

        if output_path:
            success = cv2.imwrite(output_path, self.pred_image)

            if success:
                self.add_log(f"Зображення збережено: {output_path}")
            else:
                self.add_log("Помилка під час збереження зображення")

    def add_log(self, message):
        from datetime import datetime

        time = datetime.now().strftime("%H:%M:%S")

        self.log_box.append(f"[{time}] {message}")
