import joblib
import cv2
import os
import json
import Core.Data_loader as dl
import numpy as np
import time


DEFAULT_MODEL_NAME = "first_model.joblib"
THRESHOLD = 0.5   # поріг ймовірності


class InferenceEngine:
    def __init__(self, log_callback=None):
        self.log = log_callback or print
        self.model = None
        self.metrics = {}

        self.set_model(DEFAULT_MODEL_NAME)

    def set_model(self, model_path):
        self.model = joblib.load(model_path)

        metrics_name = os.path.splitext(model_path)[0] + "_metrics.json"

        if os.path.exists(metrics_name):
            with open(metrics_name, "r", encoding="utf-8") as file:
                self.metrics = json.load(file)

            self.log("Метрики моделі завантажено")
        else:
            self.metrics = {}
            self.log("Для цієї моделі метрики не знайдено")

        self.log(f"Завантажено модель: {os.path.basename(model_path)}")

    def analyze_image(self, tested_image, template_image, log_callback=None):

        times = {}

        self.log = log_callback or self.log

        self.log("Початок аналізу")

        self.log("Перетворення зображень у відтінки сірого...")

        start = time.perf_counter()
        start_change_format = time.perf_counter()
        # Перетворення в сірий формат
        tested_image = cv2.cvtColor(tested_image, cv2.COLOR_RGBA2GRAY)
        template_image = cv2.cvtColor(template_image, cv2.COLOR_RGB2GRAY)
        end_change_format = time.perf_counter()

        times["to_grayscale_time"] = round(((end_change_format - start_change_format) * 1000), 2)

        self.log("Перевірка розмірів зображень...")

        # Перевірка розмірів зображень
        if tested_image.shape != template_image.shape:
            raise ValueError("Розміри зображень не збігаються")

        self.log("Розміри зображень збігаються")

        self.log("Обчислення різниці між зображеннями...")

        # Формування зображення різниці
        start_diff = time.perf_counter()
        diff = (tested_image.astype(np.float32) - template_image.astype(np.float32)) / 255.0
        end_diff = time.perf_counter()
        times["diff_time"] = round(((end_diff - start_diff) * 1000), 2)

        self.log("Пошук фігур на шаблонному зображенні...")

        find_start = time.perf_counter()
        # Пошук фігур
        figures = dl.find_figures(template_image)
        find_end = time.perf_counter()
        times["find_time"] = round(((find_end - find_start) * 1000), 2)

        self.log(f"Знайдено фігур: {len(figures)}")

        if not figures:
            self.log("Фігури не знайдено. Аналіз завершено")
            return tested_image.copy()

        self.log("Формування ознак для кожного фігури...")

        features_start = time.perf_counter()
        # Формування ознак, обчислення середньої яскравості пікселя клітинки
        feats = np.array([dl.figure_features(diff, c) for c in figures], np.float32)
        features_end = time.perf_counter()
        times["features_time"] = round(((features_end - features_start) * 1000), 2)

        self.log("Класифікація фігур за допомогою моделі...")

        inference_start = time.perf_counter()
        # Аналіз моделлю тестового зображення
        probs = self.model.predict_proba(feats)[:, 1]

        # Створення списку фігур з дефектами
        found = []

        for f, p in zip(figures, probs):
            if p >= THRESHOLD:
                found.append((f["box"], float(p)))

        inference_end = time.perf_counter()
        times["inference_time"] = round(((inference_end - inference_start) * 1000), 2)

        self.log(f"Виявлено фігур з дефектами: {len(found)}")

        self.log("Формування зображення з результатами...")

        draw_start = time.perf_counter()
        # Створення зображення з рамками
        result = self.draw_results(tested_image, found)

        draw_end = time.perf_counter()
        times["draw_time"] = round(((draw_end - draw_start) * 1000), 2)

        end = time.perf_counter()
        times["analyze_time"] = round(((end - start) * 1000), 2)

        return result, times

    def draw_results(self, image, found):

        # Перетворення зображення у формат BGR для OpenCV
        if len(image.shape) == 2:
            vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis = image.copy()

        font = cv2.FONT_HERSHEY_SIMPLEX

        scale = max(0.5, min(vis.shape[:2]) / 900)
        th_line = max(2, int(scale * 3))

        for (x1, y1, x2, y2), p in found:

            # Малювання рамки навколо фігури
            cv2.rectangle(
                vis,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                th_line
            )

            # Текст із ймовірністю дефекту
            label = f"Prob {p:.2f}"

            (tw, th), _ = cv2.getTextSize(
                label, font, scale, 1
            )

            ty = max(th + 10, y1 - 6)

            cv2.rectangle(
                vis,
                (x1, ty - th - 6),
                (x1 + tw + 8, ty + 4),
                (255, 255, 255),
                -1
            )

            cv2.rectangle(
                vis,
                (x1, ty - th - 6),
                (x1 + tw + 8, ty + 4),
                (0, 0, 0),
                1
            )

            cv2.putText(
                vis,
                label,
                (x1 + 4, ty - 1),
                font,
                scale,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )

        return vis
