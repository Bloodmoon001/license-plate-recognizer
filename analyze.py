import cv2
import numpy as np
import sys
sys.path.insert(0, '.')
from src import config
from src import detector

def analyze_image(path):
    print(f"\n{'='*70}")
    print(f"АНАЛИЗ: {path}")
    print(f"{'='*70}")
    
    img = cv2.imread(path)
    if img is None:
        print("Не удалось прочитать изображение!")
        return
    
    h, w = img.shape[:2]
    print(f"Размер: {w}x{h}")
    
    # HSV-анализ
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, 
                       np.array(config.WHITE_LOW, dtype=np.uint8),
                       np.array(config.WHITE_HIGH, dtype=np.uint8))
    
    white_pixels = cv2.countNonZero(mask)
    print(f"\n--- HSV-диапазон: {config.WHITE_LOW} - {config.WHITE_HIGH} ---")
    print(f"Белых пикселей: {white_pixels} ({100*white_pixels/(h*w):.1f}%)")
    
    # Посмотрим распределение HSV по изображению
    flat = hsv.reshape(-1, 3)
    print(f"\nСтатистика HSV:")
    print(f"  H: min={flat[:,0].min()}, max={flat[:,0].max()}, mean={flat[:,0].mean():.1f}")
    print(f"  S: min={flat[:,1].min()}, max={flat[:,1].max()}, mean={flat[:,1].mean():.1f}")
    print(f"  V: min={flat[:,2].min()}, max={flat[:,2].max()}, mean={flat[:,2].mean():.1f}")
    
    # Сколько пикселей попадает в диапазон
    h_min, s_min, v_min = config.WHITE_LOW
    h_max, s_max, v_max = config.WHITE_HIGH
    in_range = (flat[:,0] >= h_min) & (flat[:,1] <= s_max) & (flat[:,2] >= v_min) & (flat[:,2] <= v_max)
    print(f"  Пикселей в диапазоне: {in_range.sum()} ({100*in_range.mean():.1f}%)")
    
    # Анализ S-канала для белых/светлых областей
    light_mask = flat[:,2] > 170  # светлые области
    if light_mask.sum() > 0:
        light_h = flat[light_mask, 0]
        light_s = flat[light_mask, 1]
        print(f"\n  Светлые области (V > 170):")
        print(f"    H: min={light_h.min()}, max={light_h.max()}, mean={light_h.mean():.1f}")
        print(f"    S: min={light_s.min()}, max={light_s.max()}, mean={light_s.mean():.1f}")
    
    # Морфология маски
    from src import custom_ops
    mask_open = custom_ops.morphological_open_custom(mask, (3, 3))
    mask_close = custom_ops.morphological_close_custom(mask_open, (21, 7))
    mask_final = mask_close
    mask_pixels = cv2.countNonZero(mask_final)
    print(f"\nПосле морфологии: {mask_pixels} пикселей")
    
    contours, _ = cv2.findContours(mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Контуров найдено: {len(contours)}")
    
    for i, cnt in enumerate(contours):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  Контур {i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAILED'}")
        if not passes:
            reasons = []
            if area < config.MIN_PLATE_AREA:
                reasons.append(f"area < {config.MIN_PLATE_AREA}")
            if area > config.MAX_PLATE_AREA:
                reasons.append(f"area > {config.MAX_PLATE_AREA}")
            if aspect < config.MIN_PLATE_ASPECT:
                reasons.append(f"aspect < {config.MIN_PLATE_ASPECT}")
            if aspect > config.MAX_PLATE_ASPECT:
                reasons.append(f"aspect > {config.MIN_PLATE_ASPECT}")
            print(f"    Причина: {', '.join(reasons)}")
    
    # Запуск детектора
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = custom_ops.to_grayscale_custom(img)
    from src.preprocess import apply_clahe, denoise
    gray = apply_clahe(gray)
    gray = denoise(gray)
    
    cands = detector.detect(img, gray, method="auto")
    print(f"\n--- Итог детектора (auto): {len(cands)} кандидатов ---")
    for i, (x, y, cw, ch, score) in enumerate(cands[:10]):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")
    
    # Морфологический детектор отдельно
    cands_morph = detector.detect_morphological(gray)
    print(f"\n--- Детектор morph: {len(cands_morph)} кандидатов ---")
    for i, (x, y, cw, ch, score) in enumerate(cands_morph[:10]):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")
    
    # HSV детектор отдельно
    cands_hsv = detector.detect_hsv(img)
    print(f"\n--- Детектор hsv: {len(cands_hsv)} кандидатов ---")
    for i, (x, y, cw, ch, score) in enumerate(cands_hsv[:10]):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")

if __name__ == "__main__":
    print("Текущие параметры config:")
    print(f"  MIN_PLATE_ASPECT = {config.MIN_PLATE_ASPECT}")
    print(f"  MAX_PLATE_ASPECT = {config.MAX_PLATE_ASPECT}")
    print(f"  MIN_PLATE_AREA   = {config.MIN_PLATE_AREA}")
    print(f"  MAX_PLATE_AREA   = {config.MAX_PLATE_AREA}")
    print(f"  WHITE_LOW        = {config.WHITE_LOW}")
    print(f"  WHITE_HIGH       = {config.WHITE_HIGH}")
    
    analyze_image("data/input/test5.jpg")
    analyze_image("data/input/test6.jpg")
