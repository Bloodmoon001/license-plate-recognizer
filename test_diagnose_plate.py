# test_diagnose_plate.py
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect
from src.rectifier import rectify_simple, expand_bbox
from src.recognizer import (recognize_plate, recognize_ru_plate,
                            find_split_column)

img = cv2.imread("data/input/test1.jpg")
img_r, gray = preprocess.preprocess(img)
candidates = detect(img_r, gray, method="auto")
best = candidates[0]

expanded = expand_bbox(best, img_r.shape, pad_x_ratio=0.20, pad_y_ratio=0.12)
plate = rectify_simple(img_r, expanded)
print(f"Размер пластины: {plate.shape}")

split_x = find_split_column(plate)
print(f"split_x: {split_x} из {plate.shape[1]}")

text_full, _ = recognize_plate(plate, mode="otsu")
print(f"\n[Метод 1] {text_full}")

text_split, debug = recognize_ru_plate(plate, split_x=split_x)
print(f"[Метод 2] '{text_split}'")
print(f"    Основная: '{debug['text_main']}'")
print(f"    Регион:   '{debug['text_region']}'")

fig, axes = plt.subplots(2, 3, figsize=(18, 9))

axes[0, 0].imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title(f"Пластина\nМ1: '{text_full}'\nМ2: '{text_split}'")
axes[0, 0].axvline(split_x, color='r', linestyle='--')

axes[0, 1].imshow(debug["binary_main"], cmap="gray")
axes[0, 1].set_title(f"Основная → '{debug['text_main']}'")

axes[0, 2].imshow(debug["binary_region"], cmap="gray")
axes[0, 2].set_title(f"Регион очищенный → '{debug['text_region']}'")

axes[1, 0].imshow(cv2.cvtColor(debug["main_img"], cv2.COLOR_BGR2RGB))
axes[1, 0].set_title("Основная (цвет)")

axes[1, 1].imshow(cv2.cvtColor(debug["region_img"], cv2.COLOR_BGR2RGB))
axes[1, 1].set_title("Регион (цвет)")

axes[1, 2].imshow(cv2.cvtColor(debug["region_clean"], cv2.COLOR_BGR2RGB))
axes[1, 2].set_title("Регион после чистки компонент")

for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()