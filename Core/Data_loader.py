import glob
import os
import cv2
import numpy as np

# ------------------------------ НАЛАШТУВАННЯ ------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # папка Project
DATA_IMAGE_DIR = os.path.join(BASE_DIR, "Data", "Images")
DATA_DEFECTS_DIR = os.path.join(BASE_DIR, "Data", "Defects")
CLEAR_SUFFIX = "_clear"
DEFECTS_SUFFIX = "_defects"
GRID = 8             # фігура ділиться на GRID x GRID клітинок
SORT_CELLS = True    # впорядкувати клітинки за спаданням: дірка може бути де завгодно в фігурі,
                     # тому ознаки не повинні залежати від того, в якій клітинці вона опинилась
DARK_LEVEL = 128     # піксель темніший за це значення вважається частиною кола
MIN_AREA = 10       # менші за це плями (у пікселях) не вважаємо фігурами
IOU_MATCH = 0.5      # наскільки фігура має збігатися з рамкою з файлу, щоб мати мітку 1
# ---------------------------------------------------------------------------


def read_boxes(path):
    boxes = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                nums = line.split()
                try:
                    vals = [int(v) for v in nums[:4]]
                except ValueError:
                    continue           # заголовок чи сміття - пропускаємо
                if len(vals) == 4:
                    x1, y1, x2, y2 = vals
                    boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return np.array(boxes, int).reshape(-1, 4)


# Завантаження файлу з координатами фігур з дефектами
def find_defects_file(name):
    hits = glob.glob(os.path.join(DATA_DEFECTS_DIR, name + DEFECTS_SUFFIX + ".txt"))
    return hits[0] if hits else None


# Пошук фігур на зображенні
def find_figures(clear):

    # Перевірка кожного пікселя чи він темніший за задане значення (128), якщо - так, то значення встановлюється 1, ні - 0
    binary = (clear < DARK_LEVEL).astype(np.uint8)

    # Створення списку контурів фігур на зображенні
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    figures = []

    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue

        # координати лівого верхнього кута найменшої рамки яка охоплює контур фігури та його висота і ширина
        x, y, w, h = cv2.boundingRect(c)

        # Створення маски рамки
        mask = np.zeros((h, w), np.float32)

        # Переносимо конутр на маску та заповнюємо: 0 - поза фігурою, 1 - всередині
        cv2.drawContours(mask, [c - np.array([x, y])], -1, 1.0, -1)

        # результат: координати рамки та маска
        figures.append({"box": (x, y, x + w, y + h), "mask": mask})
    return figures

# Обчислення меж клітинок (оскільки бувають зображення різного розміру)
def _edges(n_pix):
    return np.linspace(0, n_pix, GRID + 1).astype(int)

# Отримуємо різницю фігур та маску
def figure_features(diff, figure):

    # Координати рамки фігури
    x1, y1, x2, y2 = figure["box"]

    # Вирізаєм рамку кола з зображення і значення кожного пікселя множимо на маску (1 - фігура, 0 - фон)
    crop = diff[y1:y2, x1:x2] * figure["mask"]     # значення різниці пікселів кола залишаються

    # ділить фрагмент з фігурою на 64 клітинок (8х8)
    # масиви координат країв клітинок
    ys, xs = _edges(crop.shape[0]), _edges(crop.shape[1])
    # 2D масив середніх значень яскравості клітинок, поки нулі
    means = np.zeros((GRID, GRID), np.float32)

    # Перебираєм всі клітинки
    for i in range(GRID):
        for j in range(GRID):
            # Координати клітинки
            cell = crop[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if cell.size:
                means[i, j] = cell.mean() # обчислення середнього значення яскравості пікселя в клітинці
    means = means.ravel() # 2D => 1D
    if SORT_CELLS:
        means = np.sort(means)[::-1]
    return means


def iou(a, b):
    """Обчислює коефіцієнт перетину двох прямокутних областей (IoU)."""

    # Координати першої рамки
    ax1, ay1, ax2, ay2 = a

    # Координати другої рамки
    bx1, by1, bx2, by2 = b

    # Визначення координат області перетину
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    # Обчислення ширини та висоти перетину
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    # Площа перетину
    intersection = width * height

    # Площі обох рамок
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    # Площа об'єднання
    union = area_a + area_b - intersection

    # Обчислення IoU
    if union == 0:
        return 0.0

    return intersection / union


def label_figures(figures, boxes):
    """Присвоює фігурі мітку 1, якщо воно збігається з рамкою дефекту."""

    labels = []

    for figure in figures:
        label = 0

        for box in boxes:
            if iou(figure["box"], box) >= IOU_MATCH:
                label = 1
                break

        labels.append(label)

    return labels


def load_dataset(image_dir=None):
    """Повертає X, y та номер зображення для кожної фігури."""

    image_dir = image_dir or DATA_IMAGE_DIR

    # Масив шляхів чистих зображень
    clear_files = sorted(glob.glob(os.path.join(image_dir, f"*{CLEAR_SUFFIX}.png")))

    if not clear_files:
        raise FileNotFoundError(f"У папці '{image_dir}' немає файлів *{CLEAR_SUFFIX}.png")

    # Ознаки, мітки та номери зображень
    X, y, img_id = [], [], []

    for image_index, clear_path in enumerate(clear_files):

        name = os.path.basename(clear_path)[: -len(CLEAR_SUFFIX + ".png")]
        clear_image = cv2.imread(clear_path, cv2.IMREAD_GRAYSCALE)
        test_image = cv2.imread(os.path.join(image_dir, name + ".png"), cv2.IMREAD_GRAYSCALE)

        if clear_image is None or test_image is None:
            print("пропущено (немає пари):", name); continue
        if clear_image.shape != test_image.shape:
            print(f"пропущено {name}: розміри різні"); continue

        # Обчислюємо різницю зображення
        diff = (test_image.astype(np.float32) - clear_image.astype(np.float32)) / 255.0

        # Пошук фігур на чистому зображенні
        figures = find_figures(clear_image)

        # зчитуємо координати рамок фігур з дефектами
        boxes = read_boxes(find_defects_file(name))

        # Збіги рамок чистого фігури та фігури з дефектами
        labels = label_figures(figures, boxes)

        matched = sum(labels)

        if matched < len(boxes):
            print(f"  {name}: рамок {len(boxes)}, але збіглося з колами лише {matched} - перевірте координати")
        print(f"{name}: кіл {len(figures)}, з дірками {matched}")

        # Заповнюємо масиви ознак, міток та номерів зображення
        for figure, label in zip(figures, labels):
            # додаємо список середніх значень яскравості різниць пікселів кожної клітинки
            X.append(figure_features(diff, figure))

            # Мітка кожного окремого фрагменту зображенням з фігурою: 1 - з дефектом, 0 - чисто
            y.append(label)

            # Номер зображення
            img_id.append(image_index)
    return np.array(X, np.float32), np.array(y, np.float32), np.array(img_id)
