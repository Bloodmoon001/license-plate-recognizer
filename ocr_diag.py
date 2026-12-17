# ocr_diag.py
# Диагностика OCR для кандидата [486, 419, 128, 34] на test6.jpg

import cv2
import numpy as np
import sys
sys.path.insert(0, '.')

from src import rectifier
from src import recognizer
from src import custom_ops

# --- Загружаем изображение ---
img = cv2.imread("data/input/test6.jpg")
if img is None:
    raise FileNotFoundError("data/input/test6.jpg not found")

h_orig, w_orig = img.shape[:2]
print(f"Изображение: {w_orig}x{h_orig}")

# --- Кандидат из morph-детектора (оригинальный масштаб) ---
x, y, w, h = 486, 419, 128, 34
print(f"\nКандидат: [{x}, {y}, {w}, {h}]")

# --- 1. Расширяем bbox ---
pad_x_ratio = 0.15
pad_y_ratio = 0.10
expanded = rectifier.expand_bbox((x, y, w, h), img.shape,
                                  pad_x_ratio=pad_x_ratio,
                                  pad_y_ratio=pad_y_ratio)
ex, ey, ew, eh = expanded
print(f"Расширенный bbox: [{ex}, {ey}, {ew}, {eh}]")
print(f"  pad_x = {int(w * pad_x_ratio)}, pad_y = {int(h * pad_y_ratio)}")

# --- 2. Выпрямляем пластину ---
plate = rectifier.rectify_simple(img, expanded, target_height=80)
if plate is None or plate.size == 0:
    raise RuntimeError("Plate extraction failed!")

ph, pw = plate.shape[:2]
print(f"\nВыпрямленная пластина: {pw}x{ph}")

# --- 3. Сохраняем пластину ---
import os
os.makedirs("data/output", exist_ok=True)
cv2.imwrite("data/output/test6_plate.png", plate)
print("Сохранено: data/output/test6_plate.png")

# --- 4. recognize_ru_plate ---
print("\n" + "=" * 70)
print("recognize_ru_plate")
print("=" * 70)

full_text, debug = recognizer.recognize_ru_plate(plate)

print(f"split_x       = {debug['split_x']} (из {pw} = {100*debug['split_x']/pw:.1f}%)")
print(f"text_main     = '{debug['text_main']}'")
print(f"text_region   = '{debug['text_region']}'")
print(f"full_text     = '{full_text}'")

# Сохраняем промежуточные изображения из debug
cv2.imwrite("data/output/test6_main.png", debug['main_img'])
cv2.imwrite("data/output/test6_region.png", debug['region_img'])
cv2.imwrite("data/output/test6_region_clean.png", debug['region_clean'])
cv2.imwrite("data/output/test6_binary_main.png", debug['binary_main'])
cv2.imwrite("data/output/test6_binary_region.png", debug['binary_region'])
print("Сохранены intermediate: test6_main.png, test6_region.png, "
      "test6_region_clean.png, test6_binary_main.png, test6_binary_region.png")

# --- 5. recognize_main_part_robust ---
print("\n" + "=" * 70)
print("recognize_main_part_robust")
print("=" * 70)

best_text, all_candidates = recognizer.recognize_main_part_robust(debug['main_img'])

print(f"\nЛучший результат: '{best_text}'")
print(f"\nВсе кандидаты (score, text, upscale, config, lang):")
for i, (score, text, upscale, cfg, lang) in enumerate(all_candidates):
    print(f"  #{i}: score={score:.2f}  text='{text}'  upscale={upscale}  "
          f"config='{cfg}'  lang='{lang}'")

# --- 6. Визуальная проверка bbox на изображении ---
vis = img.copy()
cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 3)
cv2.putText(vis, f"CAND [{x},{y}] {w}x{h}", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
cv2.rectangle(vis, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
cv2.putText(vis, f"EXP [{ex},{ey}] {ew}x{eh}", (ex, ey - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
cv2.imwrite("data/output/test6_bbox_debug.png", vis)
print("\nСохранено: test6_bbox_debug.png (синий=оригинал, зелёный=расширенный)")

# --- 7. Статистика HSV на пластине ---
print("\n" + "=" * 70)
print("Статистика HSV на выпрямленной пластине")
print("=" * 70)
hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
flat = hsv.reshape(-1, 3)
print(f"H: min={flat[:,0].min():3d}, max={flat[:,0].max():3d}, mean={flat[:,0].mean():.1f}")
print(f"S: min={flat[:,1].min():3d}, max={flat[:,1].max():3d}, mean={flat[:,1].mean():.1f}")
print(f"V: min={flat[:,2].min():3d}, max={flat[:,2].max():3d}, mean={flat[:,2].mean():.1f}")

# Сколько пикселей тёмные (V < 100) — это может быть проблема для OCR
dark = flat[:, 2] < 100
print(f"\nТёмные пиксели (V < 100): {dark.sum()} ({100*dark.mean():.1f}%)")
light = flat[:, 2] > 200
print(f"Светлые пиксели (V > 200): {light.sum()} ({100*light.mean():.1f}%)")

# --- 8. Статистика серого на пластине ---
print("\n" + "=" * 70)
print("Статистика серого на выпрямленной пластине")
print("=" * 70)
gray = custom_ops.to_grayscale_custom(plate)
print(f"Gray: min={gray.min():3d}, max={gray.max():3d}, mean={gray.mean():.1f}, std={gray.std():.1f}")

hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
print(f"Гистограмма (непустые бакеты):")
for b in range(0, 256, 32):
    count = hist[b:b+32].sum()
    bar = "#" * (count // 100)
    print(f"  [{b:3d}-{b+31:3d}]: {count:6d} {bar}")
