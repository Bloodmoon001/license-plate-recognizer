import cv2
import numpy as np
import sys
sys.path.insert(0, '.')
from src import config, custom_ops
from src import detector
from src.preprocess import apply_clahe, denoise

def debug_detect(path):
    print(f"\n{'='*70}")
    print(f"DEBUG: {path}")
    print(f"{'='*70}")
    
    img = cv2.imread(path)
    h, w = img.shape[:2]
    print(f"Размер: {w}x{h}")
    
    # Ресайз как в pipeline
    target_width = 1280
    scale = target_width / w
    img_resized = cv2.resize(img, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    print(f"После ресайза: {img_resized.shape[1]}x{img_resized.shape[0]}")
    
    gray = custom_ops.to_grayscale_custom(img_resized)
    gray = apply_clahe(gray)
    gray = denoise(gray)
    
    # Морфологический детектор с debug
    cands, arts = detector.detect_morphological(gray, debug=True)
    print(f"\nMorph: {len(cands)} кандидатов")
    for i, (x, y, cw, ch, score) in enumerate(cands):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")
    
    # HSV детектор с debug
    cands2, arts2 = detector.detect_hsv(img_resized, debug=True)
    print(f"\nHSV: {len(cands2)} кандидатов")
    for i, (x, y, cw, ch, score) in enumerate(cands2):
        aspect = cw / float(ch)
        print(f"  #{i}: [{x},{y},{cw}x{ch}] aspect={aspect:.1f} score={score:.3f}")
    
    # Сохраняем маски для анализа
    cv2.imwrite(f"data/output/{path.split('/')[-1]}_gray.jpg", gray)
    cv2.imwrite(f"data/output/{path.split('/')[-1]}_thresh_morph.jpg", arts['thresh'])
    cv2.imwrite(f"data/output/{path.split('/')[-1]}_closed_morph.jpg", arts['closed'])
    cv2.imwrite(f"data/output/{path.split('/')[-1]}_mask_hsv.jpg", arts2['mask'])
    
    # Анализируем morphology closed на test6
    closed = arts['closed']
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\nКонтуров на closed mask (morph): {len(contours)}")
    for i, cnt in enumerate(contours[:20]):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        bbox_area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        print(f"  #{i}: [{x},{y},{cw}x{ch}] contour_area={area:.0f} bbox_area={bbox_area} aspect={aspect:.1f}")
    
    mask_hsv = arts2['mask']
    contours2, _ = cv2.findContours(mask_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\nКонтуров на HSV mask (до морфологии): {len(contours2)}")
    for i, cnt in enumerate(contours2[:20]):
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        bbox_area = cw * ch
        aspect = cw / float(ch) if ch > 0 else 0
        print(f"  #{i}: [{x},{y},{cw}x{ch}] contour_area={area:.0f} bbox_area={bbox_area} aspect={aspect:.1f}")

if __name__ == "__main__":
    debug_detect("data/input/test5.jpg")
    debug_detect("data/input/test6.jpg")
