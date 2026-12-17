# diag_split.py
# Раздельный запуск morph и hsv детекторов на test6.jpg + трассировка
# каждого кандидата через recognizer/validator

import cv2
import sys
sys.path.insert(0, '.')

from src import preprocess
from src import detector
from src import rectifier
from src import recognizer
from src import validator
from src.pipeline import LicensePlatePipeline

PATH = "data/input/test6.jpg"

img = cv2.imread(PATH)
h_orig, w_orig = img.shape[:2]
print(f"Оригинал: {w_orig}x{h_orig}")

# Препроцессинг как в пайплайне
img_r, gray = preprocess.preprocess(img)
scale = img_r.shape[1] / img.shape[1]
inv = 1.0 / scale
print(f"Resized: {img_r.shape[1]}x{img_r.shape[0]}, scale={scale:.3f}")

# Зона интереса: x<400, y>350 в координатах оригинала
def in_roi(x_o, y_o):
    return x_o < 400 and y_o > 350

pipe = LicensePlatePipeline(detection_method="auto")

def trace(cands, method_name):
    print("\n" + "=" * 78)
    print(f"МЕТОД: {method_name} — кандидатов: {len(cands)}")
    print("=" * 78)
    for i, (x, y, w, h, score) in enumerate(cands):
        x_o, y_o = int(x * inv), int(y * inv)
        w_o, h_o = int(w * inv), int(h * inv)
        aspect = w / float(h)
        roi = "  <<< ЗОНА x<400,y>350" if in_roi(x_o, y_o) else ""
        print(f"\n#{i}: resized[{x},{y},{w}x{h}] orig[{x_o},{y_o},{w_o}x{h_o}] "
              f"aspect={aspect:.1f} score={score:.3f}{roi}")

        # Полный путь пайплайна: pad 0.15, затем pad 0.25 при необходимости
        r1 = pipe._try_recognize(img_r, (x, y, w, h, score), 0.15)
        if r1 is None:
            print("    pad=0.15: plate пустой -> пропуск")
            continue
        print(f"    pad=0.15: text='{r1['text']}' valid={r1['valid']} "
              f"conf={r1['confidence']:.2f} notes={r1['notes']}")

        r2 = None
        if (not r1["valid"]) or len(r1["text"]) < 8:
            r2 = pipe._try_recognize(img_r, (x, y, w, h, score), 0.25)
            if r2 is not None:
                print(f"    pad=0.25: text='{r2['text']}' valid={r2['valid']} "
                      f"conf={r2['confidence']:.2f} notes={r2['notes']}")

        best = r1
        if r2 is not None:
            if r2["valid"] and not r1["valid"]:
                best = r2
            elif r2["valid"] == r1["valid"] and len(r2["text"]) > len(r1["text"]):
                best = r2

        # Логика фильтра из pipeline.process
        if not best["valid"]:
            if len(best["text"]) < 6:
                print(f"    >>> ОТБРОШЕН (filter_short): len('{best['text']}')="
                      f"{len(best['text'])} < 6")
            elif best["confidence"] < pipe.min_confidence:
                print(f"    >>> ОТБРОШЕН (filter_short): conf="
                      f"{best['confidence']:.2f} < {pipe.min_confidence}")
            else:
                print(f"    >>> ПРОЙДЁТ в results (не valid, но len>=6 и conf>=порог)")
        else:
            print("    >>> ПРОЙДЁТ в results (valid)")

cands_morph = detector.detect_morphological(gray)
cands_hsv = detector.detect_hsv(img_r)

trace(cands_morph, "morph")
trace(cands_hsv, "hsv")

# --- Дополнительно: сырая OCR-строка без whitelist для кандидатов из ROI ---
print("\n" + "=" * 78)
print("СЫРОЙ TESSERACT (без whitelist, psm 7) для кандидатов из зоны x<400,y>350")
print("=" * 78)
import pytesseract
found = False
for name, cands in [("morph", cands_morph), ("hsv", cands_hsv)]:
    for i, (x, y, w, h, score) in enumerate(cands):
        if not in_roi(int(x * inv), int(y * inv)):
            continue
        found = True
        expanded = rectifier.expand_bbox((x, y, w, h), img_r.shape, 0.15, 0.10)
        plate = rectifier.rectify_simple(img_r, expanded)
        raw7 = pytesseract.image_to_string(plate, lang="rus+eng", config="--psm 7").strip()
        raw6 = pytesseract.image_to_string(plate, lang="rus+eng", config="--psm 6").strip()
        raw8 = pytesseract.image_to_string(plate, lang="rus+eng", config="--psm 8").strip()
        print(f"{name} #{i} orig[{int(x*inv)},{int(y*inv)},{int(w*inv)}x{int(h*inv)}]:")
        print(f"  psm6: '{raw6}'")
        print(f"  psm7: '{raw7}'")
        print(f"  psm8: '{raw8}'")
if not found:
    print("Кандидатов в зоне x<400, y>350 нет ни у morph, ни у hsv.")

# --- Что вообще находится в зоне x<400, y>350 оригинала ---
print("\n" + "=" * 78)
print("OCR всей зоны x<400, y>350 (оригинал) — что там написано?")
print("=" * 78)
roi_img = img[350:h_orig, 0:400]
cv2.imwrite("data/output/test6_roi_left_bottom.png", roi_img)
for psm in (6, 7, 11):
    raw = pytesseract.image_to_string(roi_img, lang="rus+eng",
                                      config=f"--psm {psm}").strip()
    print(f"  psm{psm}: '{raw[:120]}'")
