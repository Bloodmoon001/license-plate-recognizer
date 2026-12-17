# test_pipeline.py
import cv2
import sys
sys.path.insert(0, '.')
from src.pipeline import LicensePlatePipeline

# Полный пайплайн
pipe = LicensePlatePipeline(detection_method="auto")

for path in ["data/input/test5.jpg", "data/input/test6.jpg"]:
    print(f"\n{'='*70}")
    print(f"Полный пайплайн: {path}")
    print(f"{'='*70}")
    img = cv2.imread(path)
    results = pipe.process(img)
    if not results:
        print("  Ничего не найдено!")
    else:
        for i, r in enumerate(results):
            print(f"  Результат #{i}:")
            print(f"    Текст: {r['text']}")
            print(f"    Display: {r['display']}")
            print(f"    Valid: {r['valid']}")
            print(f"    Confidence: {r['confidence']:.3f}")
            print(f"    BBox: {r['bbox']}")
            print(f"    Notes: {r['notes']}")

# Проверим с методом morph
print(f"\n{'='*70}")
print("Пайплайн с method='morph'")
print(f"{'='*70}")
pipe_morph = LicensePlatePipeline(detection_method="morph")
for path in ["data/input/test5.jpg", "data/input/test6.jpg"]:
    print(f"\n  {path}:")
    img = cv2.imread(path)
    results = pipe_morph.process(img)
    if not results:
        print("    Ничего не найдено!")
    else:
        for i, r in enumerate(results):
            print(f"    Результат #{i}: {r['text']} (valid={r['valid']}, conf={r['confidence']:.3f})")

# Проверим с методом hsv
print(f"\n{'='*70}")
print("Пайплайн с method='hsv'")
print(f"{'='*70}")
pipe_hsv = LicensePlatePipeline(detection_method="hsv")
for path in ["data/input/test5.jpg", "data/input/test6.jpg"]:
    print(f"\n  {path}:")
    img = cv2.imread(path)
    results = pipe_hsv.process(img)
    if not results:
        print("    Ничего не найдено!")
    else:
        for i, r in enumerate(results):
            print(f"    Результат #{i}: {r['text']} (valid={r['valid']}, conf={r['confidence']:.3f})")