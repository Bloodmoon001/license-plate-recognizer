# test_multi.py
"""
Диагностика: показывает ВСЕХ кандидатов детектора до и после фильтрации.
Полезно, когда на фото несколько номеров, но распознаётся только часть.
"""

import sys
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from src import preprocess
from src.detector import detect, visualize_candidates
from src.rectifier import rectify_simple, expand_bbox
from src.recognizer import recognize_ru_plate, recognize_plate
from src.validator import validate_ru_plate
from src.io_utils import imread_unicode
from src.pipeline import LicensePlatePipeline


def diagnose(path):
    print(f"\n{'='*70}")
    print(f"Диагностика: {path}")
    print('='*70)

    img = imread_unicode(path)
    if img is None:
        print("❌ Не удалось открыть")
        return

    img_r, gray = preprocess.preprocess(img)
    scale = img_r.shape[1] / img.shape[1]
    print(f"Размер оригинала: {img.shape}")
    print(f"Размер после preprocess: {img_r.shape} (scale={scale:.3f})")

    # --- Все кандидаты до фильтрации ---
    candidates = detect(img_r, gray, method="auto")
    print(f"\nВсего кандидатов от детектора: {len(candidates)}")
    for i, (x, y, w, h, s) in enumerate(candidates[:15]):
        print(f"  #{i}: bbox=({x},{y},{w},{h}) area={w*h} "
              f"aspect={w/h:.2f} score={s:.2f}")

    # --- Прогон каждого кандидата через распознавание ---
    print(f"\nРаспознавание каждого кандидата:")
    for i, cand in enumerate(candidates[:10]):
        expanded = expand_bbox(cand, img_r.shape,
                       pad_x_ratio=0.15, pad_y_ratio=0.10)
        plate = rectify_simple(img_r, expanded)
        if plate is None or plate.size == 0:
            continue

        text, dbg = recognize_ru_plate(plate)
        valid, cleaned, conf, notes = validate_ru_plate(text)
        print(f"  #{i}: text='{text}' valid={valid} conf={conf:.2f}")
        print(f"       notes='{notes}'")

    # --- Полный пайплайн ---
    print(f"\nРезультат полного пайплайна:")
    pipe = LicensePlatePipeline(pad_x_ratio=0.15, pad_y_ratio=0.10)
    results = pipe.process(img)
    print(f"  Итого результатов: {len(results)}")
    for i, r in enumerate(results):
        print(f"    #{i}: {r['display']}  valid={r['valid']}  "
              f"conf={r['confidence']:.2f}  bbox={r['bbox']}")

    # --- Визуализация ---
    vis_all = visualize_candidates(img_r, candidates, top_k=10)
    vis_pipe = pipe.draw(img, results)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Исходное")
    axes[1].imshow(cv2.cvtColor(vis_all, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Все кандидаты ({len(candidates)})")
    axes[2].imshow(cv2.cvtColor(vis_pipe, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"Пайплайн: {len(results)} результатов")

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        path = "data/input/test2.jpg"
    else:
        path = sys.argv[1]
    diagnose(path)