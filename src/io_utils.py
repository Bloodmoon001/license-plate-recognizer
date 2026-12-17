# src/io_utils.py
"""
Обёртки над cv2.imread / cv2.imwrite с поддержкой кириллических
путей (Windows). OpenCV сам по себе не работает с юникод-путями.
"""

import os
import cv2
import numpy as np


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread, работающий с кириллическими путями."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(path, img):
    """cv2.imwrite, работающий с кириллическими путями."""
    ext = os.path.splitext(path)[1]
    if not ext:
        ext = ".jpg"
    try:
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False