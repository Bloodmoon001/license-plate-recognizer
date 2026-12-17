# test_rectifier.py
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect
from src.rectifier import rectify

img = cv2.imread("data/input/test1.jpg")
if img is None:
    raise FileNotFoundError("data/input/test1.jpg не найден")

img_r, gray = preprocess.preprocess(img)

# Детекция
candidates = detect(img_r, gray, method="auto", debug=False)
if not candidates:
    raise RuntimeError("Детектор ничего не нашёл — проверь config.py")

# Берём топ-1 (самый вероятный номер)
best = candidates[0]
print(f"Лучший кандидат: {best}")

# Вырезаем область
x, y, w, h, score = best
roi = img_r[y:y+h, x:x+w]

# Выпрямляем
plate = rectify(img_r, best)

print(f"Размер ROI:     {roi.shape}")
print(f"Размер пластины: {plate.shape}")

# Визуализация
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))
axes[0].set_title("Исходное с боксом")
cv2.rectangle(img_r, (x, y), (x + w, y + h), (0, 255, 0), 2)
axes[0].imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))

axes[1].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
axes[1].set_title("Вырезанный ROI (до выпрямления)")

axes[2].imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
axes[2].set_title("Выпрямленная пластина")

for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()

# Сохраним результат для следующего шага
cv2.imwrite("data/output/plate_rectified.jpg", plate)
print("\n💾 Сохранено: data/output/plate_rectified.jpg")