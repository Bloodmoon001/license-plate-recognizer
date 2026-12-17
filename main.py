import argparse
import sys
import os
import cv2

from src.pipeline import LicensePlatePipeline
from src.io_utils import imread_unicode, imwrite_unicode


def print_results(results, source_name):
    print()
    print("=" * 60)
    print(f"Источник: {source_name}")
    print("=" * 60)
    if not results:
        print("❌ Номерные знаки не обнаружены")
        return
    valid_count = sum(1 for r in results if r["valid"])
    print(f"✅ Найдено номеров: {len(results)} (валидных: {valid_count})\n")
    for i, r in enumerate(results):
        status = "✔ валидный" if r["valid"] else "⚠ невалидный"
        print(f"  #{i}: {r['display']}")
        print(f"       текст:       '{r['text']}'")
        print(f"       уверенность: {r['confidence']:.2f}")
        print(f"       статус:      {status}")
        print(f"       bbox:        {r['bbox']}")
        print(f"       notes:       {r['notes']}")
        print()


def process_image(path, pipe, save=False):
    img = imread_unicode(path)
    if img is None:
        print(f"❌ Не удалось открыть файл: {path}")
        return
    results = pipe.process(img)
    print_results(results, os.path.basename(path))
    vis = pipe.draw(img, results)
    if save:
        os.makedirs("data/output", exist_ok=True)
        out_path = os.path.join("data/output", "result_" + os.path.basename(path))
        if imwrite_unicode(out_path, vis):
            print(f"💾 Сохранено: {out_path}")
    cv2.imshow("Result", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(path, pipe, save=False):
    is_camera = path.isdigit()
    src = int(path) if is_camera else path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть источник: {path}")
        return
    writer = None
    if save:
        os.makedirs("data/output", exist_ok=True)
        out_path = "data/output/result_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        print(f"💾 Пишем видео в: {out_path}")
    print("Нажми ESC для выхода")
    seen = set()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = pipe.process(frame)
        vis = pipe.draw(frame, results)
        for r in results:
            if r["valid"] and r["text"] not in seen:
                seen.add(r["text"])
                print(f"  🚗 {r['display']}  (conf={r['confidence']:.2f})")
        if writer:
            writer.write(vis)
        cv2.imshow("Video", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Распознавание автомобильных номеров (CLI)")
    parser.add_argument("--source", required=True)
    parser.add_argument("--method", default="auto",
                        choices=["auto", "morph", "hsv"])
    parser.add_argument("--mode", default="split",
                        choices=["split", "whole"])
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    pipe = LicensePlatePipeline(
        detection_method=args.method,
        recognition_mode=args.mode,
        pad_x_ratio=0.15,
        pad_y_ratio=0.10,
        top_k=args.top_k,
    )

    src = args.source
    if src.isdigit():
        process_video(src, pipe, save=args.save)
    elif src.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        process_video(src, pipe, save=args.save)
    else:
        process_image(src, pipe, save=args.save)


if __name__ == "__main__":
    main()