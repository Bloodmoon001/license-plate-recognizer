# find_plate.py
# Поиск реального местоположения номера на test6.jpg через image_to_data

import cv2
import numpy as np
import pytesseract
import sys
sys.path.insert(0, '.')

from src import custom_ops
from src.preprocess import apply_clahe, denoise

# --- Загружаем ---
img = cv2.imread("data/input/test6.jpg")
h_orig, w_orig = img.shape[:2]
print(f"Изображение: {w_orig}x{h_orig}")

# --- Ресайз как в пайплайне ---
target_width = 1280
scale = target_width / w_orig
img_r = cv2.resize(img, (target_width, int(h_orig * scale)), interpolation=cv2.INTER_AREA)
hr, wr = img_r.shape[:2]
print(f"Resized: {wr}x{hr}, scale={scale:.3f}")

# --- image_to_data для поиска текста ---
print("\n--- pytesseract image_to_data (psm 6) ---")
data = pytesseract.image_to_data(img_r, lang="rus+eng", config="--psm 6", output_type=pytesseract.Output.DICT)
n_words = len(data['text'])
print(f"Всего слов: {n_words}")

plate_candidates = []
for i in range(n_words):
    text = data['text'][i].strip()
    x = data['left'][i]
    y = data['top'][i]
    w = data['width'][i]
    h = data['height'][i]
    conf = data['conf'][i]
    
    # Фильтр: слово достаточно длинное и широкое
    if len(text) >= 6 and w > 80 and conf > 20:
        # Конвертируем в оригинальные координаты
        x_o = int(x / scale)
        y_o = int(y / scale)
        w_o = int(w / scale)
        h_o = int(h / scale)
        aspect = w / float(h) if h > 0 else 0
        plate_candidates.append({
            'text': text, 'x': x, 'y': y, 'w': w, 'h': h,
            'x_o': x_o, 'y_o': y_o, 'w_o': w_o, 'h_o': h_o,
            'conf': conf, 'aspect': aspect
        })

print(f"\nКандидаты на номер (в resized координатах):")
for i, c in enumerate(plate_candidates):
    print(f"  #{i}: '{c['text']}'  [{c['x']},{c['y']}] {c['w']}x{c['h']} "
          f"conf={c['conf']} aspect={c['aspect']:.1f}")
    print(f"       Оригинал: [{c['x_o']},{c['y_o']}] {c['w_o']}x{c['h_o']}")

# --- Сравним с bbox кандидата из morph ---
print(f"\n{'='*70}")
print("СРАВНЕНИЕ")
print(f"{'='*70}")
print(f"Кандидат morph: [486, 419, 128, 34] -> распознаёт '7ABTOH' (НЕ номер)")
print(f"HSV кандидат:   [421, 336, 160, 61] (aspect=2.6) — ближе к номеру")

# Где находится реальный номер?
if plate_candidates:
    for c in plate_candidates:
        if len(c['text']) >= 6:
            print(f"\nРЕАЛЬНЫЙ НОМЕР (по OCR): '{c['text']}'")
            print(f"  Resized:  [{c['x']},{c['y']}] {c['w']}x{c['h']}")
            print(f"  Original: [{c['x_o']},{c['y_o']}] {c['w_o']}x{c['h_o']}")
            print(f"  aspect={c['aspect']:.1f}")
            
            # Проверим overlap с кандидатами
            # Morph candidate
            mx, my, mw, mh = 486, 419, 128, 34
            cx1, cy1 = max(mx, c['x_o']), max(my, c['y_o'])
            cx2, cy2 = min(mx + mw, c['x_o'] + c['w_o']), min(my + mh, c['y_o'] + c['h_o'])
            inter = max(0, cx2 - cx1) * max(0, cy2 - cy1)
            union = mw * mh + c['w_o'] * c['h_o'] - inter
            iou = inter / union if union > 0 else 0
            print(f"  IoU с morph [486,419,128,34]: {iou:.3f}")
            
            # HSV candidate
            hx, hy, hw, hh = 421, 336, 160, 61
            cx1, cy1 = max(hx, c['x_o']), max(hy, c['y_o'])
            cx2, cy2 = min(hx + hw, c['x_o'] + c['w_o']), min(hy + hh, c['y_o'] + c['h_o'])
            inter = max(0, cx2 - cx1) * max(0, cy2 - cy1)
            union = hw * hh + c['w_o'] * c['h_o'] - inter
            iou2 = inter / union if union > 0 else 0
            print(f"  IoU с HSV  [421,336,160,61]: {iou2:.3f}")

# --- Сохраним debug-картинку ---
vis = img.copy()
for i, c in enumerate(plate_candidates):
    color = (0, 255, 255)
    cv2.rectangle(vis, (c['x_o'], c['y_o']), (c['x_o'] + c['w_o'], c['y_o'] + c['h_o']), color, 3)
    cv2.putText(vis, f"OCR: {c['text']}", (c['x_o'], c['y_o'] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

# Morph candidate
cv2.rectangle(vis, (486, 419), (486 + 128, 419 + 34), (255, 0, 0), 3)
cv2.putText(vis, "Morph [486,419]", (486, 419 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

cv2.imwrite("data/output/test6_plate_search.png", vis)
print("\nСохранено: data/output/test6_plate_search.png")
print("  Синий = найденный OCR текст")
print("  Красный = morph кандидат [486,419,128,34]")
