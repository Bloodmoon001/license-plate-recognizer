# test_full_pipeline.py
# Полный пайплайн: детекция → расширение bbox → выпрямление → распознавание

import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect
from src.rectifier import rectify, expand_bbox
from src.recognizer import recognize_plate


def recognize_image(path,
                    pad_x_ratio=0.15,
                    pad_y_ratio=0.10):
    """
    Полный пайплайн для одного изображения.

    Параметры
    ---------
    path : str — путь к изображению
    pad_x_ratio : float — расширение bbox по X (чтобы захватить регион)
    pad_y_ratio : float — расширение bbox по Y

    Возвращает
    ----------
    vis : np.ndarray — исходное изображение с боксом и текстом
    plate : np.ndarray — выпрямленная пластина
    text : str — распознанный номер
    info : str — отладочная строка
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Не найдено: {path}")

    # 1. Предобработка
    img_r, gray = preprocess.preprocess(img)

    # 2. Детекция
    candidates = detect(img_r, gray, method="auto")
    if not candidates:
        return img_r, None, None, "Номер не найден"

    # 3. Берём топ-1
    best = candidates[0]
    x, y, w, h, score = best

    # 4. Расширяем bbox, чтобы захватить регион
    expanded = expand_bbox(best, img_r.shape,
                           pad_x_ratio=pad_x_ratio,
                           pad_y_ratio=pad_y_ratio)

    # 5. Выпрямление
    plate = rectify(img_r, expanded)

    # 6. Распознавание
    text, _ = recognize_plate(plate, mode="otsu")

    # 7. Рисуем результат
    vis = img_r.copy()
    ex, ey, ew, eh = expanded
    # Исходный bbox — тонкая зелёная рамка
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    # Расширенный bbox — толстая жёлтая рамка
    cv2.rectangle(vis, (ex, ey), (ex + ew, ey + eh), (0, 255, 255), 2)
    # Текст сверху
    cv2.putText(vis, text, (ex, ey - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    return vis, plate, text, f"score={score:.2f}, bbox=({x},{y},{w},{h})"


# --- Основной тест ---
path = "data/input/test1.jpg"
vis, plate, text, info = recognize_image(path)

print(f"Распознанный номер: '{text}'")
print(f"Информация: {info}")
print(f"Длина номера: {len(text)} символов")

# --- Визуализация ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
axes[0].set_title("Результат: детекция + расширение + распознавание")

if plate is not None:
    axes[1].imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Выпрямленная пластина (распознано: {text})")
else:
    axes[1].text(0.5, 0.5, "Пластина не найдена",
                 ha="center", va="center")
    axes[1].axis("off")

# Крупный вид распознанного
if plate is not None:
    big = cv2.resize(plate, None, fx=2, fy=2,
                     interpolation=cv2.INTER_CUBIC)
    axes[2].imshow(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"Увеличенно (распознано: '{text}')")
else:
    axes[2].axis("off")

for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()

# Сохраняем результат
if plate is not None:
    cv2.imwrite("data/output/result.jpg", vis)
    cv2.imwrite("data/output/plate_final.jpg", plate)
    print("\n💾 Сохранено:")
    print("   - data/output/result.jpg")
    print("   - data/output/plate_final.jpg")