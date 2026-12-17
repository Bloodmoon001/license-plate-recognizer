# test_detector.py
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect, visualize_candidates

img = cv2.imread("data/input/test1.jpg")
if img is None:
    raise FileNotFoundError(
        "Не найдено data/input/test1.jpg — проверь путь и имя файла"
    )
print(f"Размер изображения: {img.shape}")

img_r, gray = preprocess.preprocess(img)

candidates, debug_arts = detect(img_r, gray, method="auto", debug=True)

print(f"\nНайдено кандидатов: {len(candidates)}")
for i, c in enumerate(candidates[:5]):
    print(f"  #{i}: x={c[0]} y={c[1]} w={c[2]} h={c[3]} score={c[4]:.3f}")

vis = visualize_candidates(img_r, candidates)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes[0, 0].imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Исходное")
axes[0, 1].imshow(debug_arts["grad_x"], cmap="gray")
axes[0, 1].set_title("Sobel X")
axes[0, 2].imshow(debug_arts["thresh"], cmap="gray")
axes[0, 2].set_title("Thresh")
axes[1, 0].imshow(debug_arts["closed"], cmap="gray")
axes[1, 0].set_title("Морфология")
axes[1, 1].imshow(debug_arts["mask"], cmap="gray")
axes[1, 1].set_title("HSV-маска")
axes[1, 2].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
axes[1, 2].set_title("Кандидаты")

for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()