import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from src.pipeline import LicensePlatePipeline
from src.io_utils import imread_unicode
from src.metrics import match_plates, normalize_plate


GROUND_TRUTH = {
    "test1.jpg": ["A333MO99"],
    "test2.jpg": [],
    "test3.jpg": ["T006TC86", "P006XM86"],
    "test4.jpg": ["E777BH77", "E050KX71"],
    "test5.jpg": ["B587OP35"],
    "test6.jpg": ["M731MO190"],
    "test7.jpg": ["E060KX177"],
    "test8.jpg": [],
    "test9.jpg": [],
    "test10.jpg": [],
}

INPUT_DIR = "data/input"


def main():
    pipe = LicensePlatePipeline(
    detection_method="auto",
    recognition_mode="split",
    pad_x_ratio=0.15,
    pad_y_ratio=0.10,
    top_k=10,
    filter_short=True,
    min_confidence=0.3,
)

    total_gt = 0
    total_pred = 0
    matched = 0
    false_positives = 0
    all_cer = []
    exact_files = 0

    print()
    print("=" * 100)
    print(f"{'Файл':<14} {'Эталон':<26} {'Предсказано':<36} {'Метрика'}")
    print("=" * 100)

    for fname, gt_list in GROUND_TRUTH.items():
        path = os.path.join(INPUT_DIR, fname)
        img = imread_unicode(path)
        if img is None:
            print(f"{fname:<14} ⚠ Файл не найден: {path}")
            continue
        results = pipe.process(img)
        pred_list = [r["text"] for r in results if r["valid"]]
        pred_all = [r["text"] for r in results]
        gt_str = ", ".join(gt_list) if gt_list else "—"
        pred_str = ", ".join(pred_all) if pred_all else "—"
        m, cer_list = match_plates(pred_list, gt_list)
        total_gt += len(gt_list)
        total_pred += len(pred_list)
        matched += m
        false_positives += max(0, len(pred_list) - m)
        all_cer.extend(cer_list)
        is_exact = (m == len(gt_list) and len(pred_list) == len(gt_list))
        if is_exact and gt_list:
            exact_files += 1
        status = "[OK]" if is_exact else "[MISS]"
        if not gt_list and not pred_list:
            status = "[OK]"
        print(f"{fname:<14} {gt_str:<26} {pred_str:<36} {status}")

    print("=" * 100)
    print()
    precision = matched / total_pred if total_pred else 0.0
    recall = matched / total_gt if total_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    avg_cer = sum(all_cer) / len(all_cer) if all_cer else 0.0

    print("ИТОГОВЫЕ МЕТРИКИ")
    print("-" * 40)
    print(f"  GT-номеров всего:           {total_gt}")
    print(f"  Предсказано (валидных):     {total_pred}")
    print(f"  Правильно распознано:       {matched}")
    print(f"  Ложных срабатываний:        {false_positives}")
    print()
    print(f"  Precision:                  {precision:.4f}")
    print(f"  Recall:                     {recall:.4f}")
    print(f"  F1-score:                   {f1:.4f}")
    print(f"  Средний CER:                {avg_cer:.4f}")
    print(f"  Точных файлов:              {exact_files} "
          f"/ {sum(1 for v in GROUND_TRUTH.values() if v)}")
    print()


if __name__ == "__main__":
    main()