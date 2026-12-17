import cv2
import numpy as np
import os

from . import config
from . import custom_ops


# Вычисляет метрику IoU (Intersection over Union) — степень пересечения двух прямоугольников.
# Нужна для NMS, чтобы понимать, насколько сильно боксы накладываются друг на друга.
def _intersection_over_union(box_a, box_b):
    ax1, ay1, aw, ah = box_a[:4]
    bx1, by1, bw, bh = box_b[:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


# NMS (Подавление немаксимумов). Оставляет самые уверенные боксы и удаляет дубликаты.
# Если два метода нашли один и тот же номер, оставляем только один бокс.
def non_max_suppression(boxes, iou_thresh=0.3):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True) # Сортируем по уверенности (score)
    kept = []
    for box in boxes:
        if all(_intersection_over_union(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


# Геометрический фильтр. Отсеивает мусор (фары, вывески), который не похож на номер.
# Проверяет площадь и соотношение сторон (ширина / высота).
def _passes_geometry_filter(x, y, w, h, area_min, area_max,
                            aspect_min, aspect_max):
    area = w * h
    if area < area_min or area > area_max:
        return False
    aspect = w / float(h) if h > 0 else 0
    if aspect < aspect_min or aspect > aspect_max:
        return False
    return True


def _score_by_aspect(aspect, ideal=4.5, tolerance=2.0):
    diff = abs(aspect - ideal)
    if diff >= tolerance:
        return 0.0
    return 1.0 - diff / tolerance


# МЕТОД 1: Морфологический (поиск вертикальных границ символов)
def detect_morphological(gray, debug=False):
    # 1. Собственный оператор Собеля (ищет перепады яркости слева-направо, т.е. буквы)
    grad_x = custom_ops.sobel_x_custom(gray)
    # 2. Собственное размытие по Гауссу (убирает шум с границ)
    blur = custom_ops.gaussian_blur_custom(grad_x, size=3, sigma=1.0)
    # 3. Собственная бинаризация Оцу (делает картинку чисто черно-белой)
    binary, _ = custom_ops.binarize_otsu_custom(blur)

    # 4. Собственная морфология. Ядро (11, 3) склеивает отдельные буквы в один сплошной номер.
    closed = custom_ops.morphological_close_custom(binary, (11, 3))
    closed = custom_ops.morphological_open_custom(closed, (3, 3))

    # 5. Поиск контуров (OpenCV) и фильтрация по геометрии
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not _passes_geometry_filter(x, y, w, h, config.MIN_PLATE_AREA, config.MAX_PLATE_AREA, config.MIN_PLATE_ASPECT, config.MAX_PLATE_ASPECT):
            continue
        area = w * h
        aspect = w / float(h)
        score = 0.7 * _score_by_aspect(aspect) + 0.3 * min(1.0, area / 20000.0)
        candidates.append((x, y, w, h, score))

    candidates.sort(key=lambda c: c[4], reverse=True)
    if debug:
        return candidates, {"grad_x": grad_x, "thresh": binary, "closed": closed}
    return candidates


# МЕТОД 2: HSV (поиск белых прямоугольных областей по цвету)
def detect_hsv(img_bgr, debug=False):
    # 1. Перевод в пространство HSV
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # 2. Наложение маски: оставляем только белый цвет (номера)
    mask = cv2.inRange(hsv, np.array(config.WHITE_LOW, dtype=np.uint8), np.array(config.WHITE_HIGH, dtype=np.uint8))
    
    # 3. Собственная морфология: убираем шум и склеиваем символы номера
    mask = custom_ops.morphological_open_custom(mask, (3, 3))
    mask = custom_ops.morphological_close_custom(mask, (11, 3))

    # 4. Поиск контуров и фильтрация
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not _passes_geometry_filter(x, y, w, h, config.MIN_PLATE_AREA, config.MAX_PLATE_AREA, config.MIN_PLATE_ASPECT, config.MAX_PLATE_ASPECT):
            continue
        area = w * h
        aspect = w / float(h)
        # Оценка уверенности для HSV: учитываем заполненность (насколько контур заполняет прямоугольник)
        contour_area = cv2.contourArea(cnt)
        fill_ratio = contour_area / float(area) if area > 0 else 0
        score = 0.5 * _score_by_aspect(aspect) + 0.5 * min(1.0, fill_ratio / 0.8)
        candidates.append((x, y, w, h, score))

    candidates.sort(key=lambda c: c[4], reverse=True)
    if debug:
        return candidates, {"mask": mask}
    return candidates


# МЕТОД 3: Каскад Хаара (нейросетевой детектор из OpenCV)
def detect_haar(gray, debug=False):
    if not hasattr(cv2, 'CascadeClassifier'):
        return []
        
    cascade_path = os.path.join("data", "models", "haarcascade_russian_plate_number.xml")
    if not os.path.exists(cascade_path):
        return []
    
    plate_cascade = cv2.CascadeClassifier(cascade_path)
    if plate_cascade.empty():
        return []

    # Ищем номера разных размеров на сером изображении
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 10), maxSize=(400, 150))
    
    candidates = []
    for (x, y, w, h) in plates:
        area = w * h
        aspect = w / float(h)
        if _passes_geometry_filter(x, y, w, h, config.MIN_PLATE_AREA, config.MAX_PLATE_AREA, config.MIN_PLATE_ASPECT, config.MAX_PLATE_ASPECT):
            score = _score_by_aspect(aspect) * 0.8 + min(1.0, area / 20000.0) * 0.2
            candidates.append((x, y, w, h, score))
            
    candidates.sort(key=lambda c: c[4], reverse=True)
    return candidates


# Главная функция детекции: объединяет методы и убирает дубликаты через NMS
def detect(img_bgr, gray, method="auto", debug=False):
    debug_artifacts = {}
    if method == "morph":
        cands = detect_morphological(gray, debug=debug)
    elif method == "hsv":
        cands = detect_hsv(img_bgr, debug=debug)
    elif method == "haar":
        cands = detect_haar(gray, debug=debug)
    elif method == "auto":
        c1 = detect_morphological(gray, debug=False)
        c2 = detect_hsv(img_bgr, debug=False)
        c3 = detect_haar(gray, debug=False)
        # NMS убирает наложения (если один номер нашли дважды)
        cands = non_max_suppression(c1 + c2 + c3, iou_thresh=0.3)
    else:
        raise ValueError(f"Неизвестный метод: {method}")

    if debug:
        return cands, debug_artifacts
    return cands


# Отрисовка найденных кандидатов (для отладки)
def visualize_candidates(img_bgr, candidates, top_k=15):
    out = img_bgr.copy()
    for i, (x, y, w, h, score) in enumerate(candidates[:top_k]):
        color = (0, 255, 0) if i == 0 else (0, 165, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, f"#{i} {score:.2f}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out