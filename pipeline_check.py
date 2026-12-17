# pipeline_check.py
# Детальная трассировка пайплайна для test6.jpg

import cv2
import sys
sys.path.insert(0, '.')

from src.pipeline import LicensePlatePipeline
from src import preprocess
from src import detector

PATH = "data/input/test6.jpg"

img = cv2.imread(PATH)
h_orig, w_orig = img.shape[:2]
print(f"Изображение: {w_orig}x{h_orig}")

# --- 1. Препроцессинг (как внутри pipe) ---
img_r, gray = preprocess.preprocess(img)
scale = img_r.shape[1] / img.shape[1]
inv = 1.0 / scale
print(f"Resized: {img_r.shape[1]}x{img_r.shape[0]}, scale={scale:.3f}")

# --- 2. Вызовем detector.detect() напрямую ---
candidates = detector.detect(img_r, gray, method="auto")
print(f"\n{'='*70}")
print(f"detector.detect('auto') вернул {len(candidates)} кандидатов")
print(f"{'='*70}")
for i, (x, y, w, h, score) in enumerate(candidates):
    x_o, y_o = int(x * inv), int(y * inv)
    w_o, h_o = int(w * inv), int(h * inv)
    print(f"  #{i}: resized[{x},{y},{w}x{h}] orig[{x_o},{y_o},{w_o}x{h_o}] "
          f"aspect={w/h:.1f} score={score:.3f}")

# --- 3. Создаём пайплайн ---
print(f"\n{'='*70}")
print("Создаём LicensePlatePipeline")
print(f"{'='*70}")
pipe = LicensePlatePipeline(
    detection_method="auto",
    pad_x_ratio=0.15,
    pad_y_ratio=0.10,
    top_k=15,
)

# --- 4. Вызовем pipe.process() ---
print(f"\n{'='*70}")
print("Вызов pipe.process(img)")
print(f"{'='*70}")
results = pipe.process(img)
print(f"pipe.process() вернул {len(results)} результатов")

if results:
    print("\nДетализация результатов:")
    for i, r in enumerate(results):
        print(f"  #{i}:")
        print(f"    bbox:          {r['bbox']}")
        print(f"    text:          '{r['text']}'")
        print(f"    valid:         {r['valid']}")
        print(f"    confidence:    {r['confidence']:.3f}")
        print(f"    pad_used:      {r['pad_used']}")
        print(f"    display:       {r['display']}")
        print(f"    notes:         {r['notes']}")
else:
    print("  (пусто)")

# --- 5. Проверка зоны [420, 338, 156×58] ---
print(f"\n{'='*70}")
print("Проверка зоны [420, 338, 156x58] (HSV-номер)")
print(f"{'='*70}")

# Координаты в resized:
x_hsv_r = int(420 * scale)
y_hsv_r = int(338 * scale)
w_hsv_r = int(156 * scale)
h_hsv_r = int(58 * scale)
print(f"В resized-координатах: [{x_hsv_r},{y_hsv_r},{w_hsv_r}x{h_hsv_r}]")

# Проверяем каждый кандидат
found_in_candidates = False
for i, (x, y, w, h, score) in enumerate(candidates):
    x_o, y_o = int(x * inv), int(y * inv)
    w_o, h_o = int(w * inv), int(h * inv)
    
    # Вычислим IoU с зоной интереса
    cx1 = max(x_o, 420)
    cy1 = max(y_o, 338)
    cx2 = min(x_o + w_o, 420 + 156)
    cy2 = min(y_o + h_o, 338 + 58)
    inter = max(0, cx2 - cx1) * max(0, cy2 - cy1)
    union = w_o * h_o + 156 * 58 - inter
    iou = inter / union if union > 0 else 0
    
    if iou > 0:
        found_in_candidates = True
        print(f"\n  Найден кандидат #{i}: [{x_o},{y_o},{w_o}x{h_o}] score={score:.3f}")
        print(f"  IoU с [420,338,156x58] = {iou:.3f}")
        print(f"  Координаты в resized: [{x},{y},{w}x{h}]")
        
        # Что вернёт _try_recognize?
        r = pipe._try_recognize(img_r, (x, y, w, h, score), 0.15)
        if r:
            print(f"  _try_recognize(pad=0.15): text='{r['text']}' valid={r['valid']} conf={r['confidence']:.3f}")
        
        r2 = pipe._try_recognize(img_r, (x, y, w, h, score), 0.25)
        if r2:
            print(f"  _try_recognize(pad=0.25): text='{r2['text']}' valid={r2['valid']} conf={r2['confidence']:.3f}")

if not found_in_candidates:
    print("\n  Никто из кандидатов НЕ пересекается с зоной [420,338,156x58]")
    print("\n  Проверяем overlap по осям X и Y:")
    for i, (x, y, w, h, score) in enumerate(candidates):
        x_o, y_o = int(x * inv), int(y * inv)
        w_o, h_o = int(w * inv), int(h * inv)
        
        # overlap по X
        x_overlap = max(0, min(x_o + w_o, 576) - max(x_o, 420))
        # overlap по Y
        y_overlap = max(0, min(y_o + h_o, 396) - max(y_o, 338))
        
        if x_overlap > 0 or y_overlap > 0:
            print(f"  Кандидат #{i}: [{x_o},{y_o},{w_o}x{h_o}] "
                  f"overlap_X={x_overlap}, overlap_Y={y_overlap} score={score:.3f}")

# --- 6. Запуск test_metrics.py ---
print(f"\n{'='*70}")
print("Запуск test_metrics.py")
print(f"{'='*70}")
import subprocess
result = subprocess.run(
    [sys.executable, "test_metrics.py"],
    capture_output=True, text=True, encoding="utf-8", errors="replace"
)
print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr[-500:])
