import cv2
import numpy as np
import sys
sys.path.insert(0, '.')
from src import config, custom_ops
from src import detector
from src.preprocess import apply_clahe, denoise

def visualize(path):
    print(f"\n{'='*80}")
    print(f"VISUALIZE: {path}")
    print(f"{'='*80}")
    
    img = cv2.imread(path)
    h, w = img.shape[:2]
    
    # Ресайз
    target_width = 1280
    scale = target_width / w
    img_resized = cv2.resize(img, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    
    # HSV mask
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.WHITE_LOW, dtype=np.uint8),
                       np.array(config.WHITE_HIGH, dtype=np.uint8))
    
    # Morph candidates
    cands_morph = detector.detect_morphological(cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY))
    cands_hsv = detector.detect_hsv(img_resized)
    
    # Рисуем на resized изображении
    vis = img_resized.copy()
    
    # Morph candidates - red
    for i, (x, y, cw, ch, score) in enumerate(cands_morph):
        cv2.rectangle(vis, (x, y), (x + cw, y + ch), (0, 0, 255), 3)
        cv2.putText(vis, f"M#{i} {score:.2f}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # HSV candidates - blue
    for i, (x, y, cw, ch, score) in enumerate(cands_hsv):
        cv2.rectangle(vis, (x, y), (x + cw, y + ch), (255, 0, 0), 3)
        cv2.putText(vis, f"H#{i} {score:.2f}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    fname = path.replace('\\\\', '/').split('/')[-1].replace('.jpg', '')
    cv2.imwrite(f'data/output/{fname}_vis.jpg', vis)
    cv2.imwrite(f'data/output/{fname}_mask_hsv.jpg', mask)
    
    # Масштабируем обратно для удобства просмотра
    vis_orig = cv2.resize(vis, (w, h))
    cv2.imwrite(f'data/output/{fname}_vis_orig.jpg', vis_orig)
    
    print(f"Сохранено:")
    print(f"  {fname}_vis.jpg - resized с кандидатами")
    print(f"  {fname}_mask_hsv.jpg - HSV маска")
    print(f"  {fname}_vis_orig.jpg - scaled back to original")
    
    # Показываем статистику
    print(f"\nКандидаты morph: {len(cands_morph)}")
    for i, (x, y, cw, ch, score) in enumerate(cands_morph):
        print(f"  M#{i}: [{x},{y}] {cw}x{ch} aspect={cw/ch:.1f} score={score:.3f}")
    print(f"\nКандидаты HSV: {len(cands_hsv)}")
    for i, (x, y, cw, ch, score) in enumerate(cands_hsv):
        print(f"  H#{i}: [{x},{y}] {cw}x{ch} aspect={cw/ch:.1f} score={score:.3f}")

if __name__ == "__main__":
    visualize("data/input/test5.jpg")
    visualize("data/input/test6.jpg")
