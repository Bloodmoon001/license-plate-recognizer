import cv2
import numpy as np
import sys
sys.path.insert(0, '.')
from src import config, custom_ops
from src import detector
from src.preprocess import apply_clahe, denoise

def deep_debug(path):
    print(f"\n{'='*80}")
    print(f"DEEP DEBUG: {path}")
    print(f"{'='*80}")
    
    img = cv2.imread(path)
    h, w = img.shape[:2]
    print(f"Оригинал: {w}x{h}")
    
    # Ресайз как в pipeline
    target_width = 1280
    scale = target_width / w
    img_resized = cv2.resize(img, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    h2, w2 = img_resized.shape[:2]
    print(f"После ресайза: {w2}x{h2}, scale={scale:.2f}")
    
    gray = custom_ops.to_grayscale_custom(img_resized)
    gray = apply_clahe(gray)
    gray = denoise(gray)
    
    # --- ТЕСТ 1: Текущие параметры ---
    print("\n--- ТЕКУЩИЕ ПАРАМЕТРЫ ---")
    
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.WHITE_LOW, dtype=np.uint8),
                       np.array(config.WHITE_HIGH, dtype=np.uint8))
    mask_open = custom_ops.morphological_open_custom(mask, (3, 3))
    mask_close = custom_ops.morphological_close_custom(mask_open, (21, 7))
    
    contours, _ = cv2.findContours(mask_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"HSV контуров: {len(contours)}")
    for i, cnt in enumerate(contours):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAIL'}")
    
    # --- ТЕСТ 2: Увеличенное ядро close (21, 15) ---
    print("\n--- ЯДРО CLOSE (21, 15) ---")
    mask_open2 = custom_ops.morphological_open_custom(mask, (3, 3))
    mask_close2 = custom_ops.morphological_close_custom(mask_open2, (21, 15))
    contours2, _ = cv2.findContours(mask_close2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"HSV контуров: {len(contours2)}")
    for i, cnt in enumerate(contours2):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAIL'}")
    
    # --- ТЕСТ 3: Ещё больше (31, 15) ---
    print("\n--- ЯДРО CLOSE (31, 15) ---")
    mask_open3 = custom_ops.morphological_open_custom(mask, (3, 3))
    mask_close3 = custom_ops.morphological_close_custom(mask_open3, (31, 15))
    contours3, _ = cv2.findContours(mask_close3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"HSV контуров: {len(contours3)}")
    for i, cnt in enumerate(contours3):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAIL'}")
    
    # --- ТЕСТ 4: MIN_PLATE_ASPECT = 1.5 ---
    print("\n--- ЯДРО CLOSE (21, 15), MIN_PLATE_ASPECT=1.5 ---")
    old_aspect = config.MIN_PLATE_ASPECT
    config.MIN_PLATE_ASPECT = 1.5
    contours4, _ = cv2.findContours(mask_close2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"HSV контуров: {len(contours4)}")
    for i, cnt in enumerate(contours4):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAIL'}")
    config.MIN_PLATE_ASPECT = old_aspect
    
    # --- ТЕСТ 5: MIN_PLATE_AREA = 300 ---
    print("\n--- ЯДРО CLOSE (21, 15), MIN_PLATE_AREA=300 ---")
    old_area = config.MIN_PLATE_AREA
    config.MIN_PLATE_AREA = 300
    contours5, _ = cv2.findContours(mask_close2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"HSV контуров: {len(contours5)}")
    for i, cnt in enumerate(contours5):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        passes = (config.MIN_PLATE_AREA <= area <= config.MAX_PLATE_AREA and
                  config.MIN_PLATE_ASPECT <= aspect <= config.MAX_PLATE_ASPECT)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] area={area} aspect={aspect:.1f} {'OK' if passes else 'FAIL'}")
    config.MIN_PLATE_AREA = old_area
    
    # --- Сохраняем маски ---
    fname = path.replace('\\\\', '/').split('/')[-1].replace('.jpg', '')
    cv2.imwrite(f'data/output/{fname}_mask_orig.jpg', mask)
    cv2.imwrite(f'data/output/{fname}_mask_close21_7.jpg', mask_close)
    cv2.imwrite(f'data/output/{fname}_mask_close21_15.jpg', mask_close2)
    cv2.imwrite(f'data/output/{fname}_mask_close31_15.jpg', mask_close3)
    print(f"\nСохранены маски: {fname}_mask_*.jpg")
    
    # --- Итоговый детектор ---
    print("\n--- ИТОГОВЫЙ ДЕТЕКТОР (auto) ---")
    cands = detector.detect(img_resized, gray, method="auto")
    print(f"Кандидатов: {len(cands)}")
    for i, (x, y, cw, ch, score) in enumerate(cands):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")

if __name__ == "__main__":
    deep_debug("data/input/test5.jpg")
    deep_debug("data/input/test6.jpg")
