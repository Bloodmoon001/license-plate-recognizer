#предобработка
import cv2
import numpy as np

from . import custom_ops


def resize_keep_ratio(img, target_width=1280): #Масштабирование, Оттенки серого
    h, w = img.shape[:2]
    if w == target_width:
        return img
    scale = target_width / w
    return cv2.resize(img, (target_width, int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def apply_clahe(gray, clip=2.0, grid=(8, 8)): #выравниваем освещение
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    return clahe.apply(gray)


def denoise(gray, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(gray, d, sigma_color, sigma_space) #убираем шум и «зернистость»


def preprocess(img, target_width=1280):
    img = resize_keep_ratio(img, target_width)
    gray = custom_ops.to_grayscale_custom(img)
    gray = apply_clahe(gray)
    gray = denoise(gray)
    return img, gray