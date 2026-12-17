# test_recognizer.py
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect
from src.rectifier import rectify
from src.recognizer import (recognize_plate, recognize_by_segments,
                            visualize_ocr_steps)

img = cv2.imread("data/input/test1.jpg")
if img is None:
    raise FileNotFoundError("data/input/test1.jpg не найден")

img_r, gray = preprocess.preprocess(img)
candidates = detect(img_r, gray, method="auto")

if not candidates:
    raise RuntimeError("Детектор ничего не нашёл")

best = candidates[0]
plate = rectify(img_r, best)
print(f"Пластина: {plate.shape}")

# --- Метод 1: весь номер целиком через Tesseract ---
print("\n=== Метод 1: Tesseract на всю пластину ===")
for mode in ["adaptive", "otsu", "raw"]:
    text, raw = recognize_plate(plate, mode=mode)
    print(f"  [{mode:8s}] → '{text}'  (raw: {raw.strip()!r})")

# --- Метод 2: по сегментам ---
print("\n=== Метод 2: Пофрагментное распознавание ===")
text_seg, chars = recognize_by_segments(plate)
print(f"  Символов выделено: {len(chars)}")
print(f"  Результат: '{text_seg}'")

# --- Визуализация ---
steps = visualize_ocr_steps(plate)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

axes[0, 0].imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Выпрямленная пластина")

axes[0, 1].imshow(steps["gray"], cmap="gray")
axes[0, 1].set_title("Grayscale")

axes[0, 2].imshow(steps["processed"], cmap="gray")
axes[0, 2].set_title("После порога (в Tesseract)")

# Отдельные символы
if chars:
    for i, ch in enumerate(chars[:6]):
        r, c = divmod(i + 3, 3)
        if r < 2:
            axes[r, c].imshow(ch, cmap="gray")
            axes[r, c].set_title(f"Символ {i+1}")
else:
    axes[1, 0].text(0.5, 0.5, "Символы не найдены",
                    ha="center", va="center")
    axes[1, 0].axis("off")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.show()