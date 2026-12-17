import cv2
import numpy as np


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def expand_bbox(bbox, img_shape, pad_x_ratio=0.20, pad_y_ratio=0.10):
    x, y, w, h = bbox[:4]
    H, W = img_shape[:2]
    pad_x = int(w * pad_x_ratio)
    pad_y = int(h * pad_y_ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(W, x + w + pad_x)
    y2 = min(H, y + h + pad_y)
    return (x1, y1, x2 - x1, y2 - y1)


def deskew_plate(roi):
    # Выравнивание по Хафу отключено, так как оно ломало номера
    return roi


def rectify_simple(img, bbox, target_height=80):
    x, y, w, h = bbox[:4]
    H, W = img.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    roi = img[y1:y2, x1:x2]
    
    if roi.size == 0:
        return roi
        
    roi = deskew_plate(roi)
    return _resize_to_height(roi, target_height)


def _resize_to_height(img, target_height):
    h, w = img.shape[:2]
    if h == target_height:
        return img
    scale = target_height / h
    return cv2.resize(img, (int(w * scale), target_height), interpolation=cv2.INTER_CUBIC)


def rectify(img, bbox, target_height=80):
    return rectify_simple(img, bbox, target_height)