#собственные операции ЦОИ
import numpy as np


def to_grayscale_custom(img): #переводит BGR-изображение в оттенки серого.
    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def convolve2d(image, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float32),
                    ((ph, ph), (pw, pw)), mode="edge")
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel_x_custom(gray):
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    result = convolve2d(gray, kx)
    return np.clip(np.abs(result), 0, 255).astype(np.uint8)


def sobel_y_custom(gray):
    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    result = convolve2d(gray, ky)
    return np.clip(np.abs(result), 0, 255).astype(np.uint8)


def gaussian_blur_custom(gray, size=3, sigma=1.0):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return np.clip(convolve2d(gray, kernel), 0, 255).astype(np.uint8)


def otsu_threshold_custom(gray): #автоматически подбирает порог бинаризации.
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = 0.0
    threshold = 0

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t

    return threshold


def binarize_otsu_custom(gray): #пиксели выше порога → белые (255), остальные → чёрные (0).
    t = otsu_threshold_custom(gray)
    binary = np.where(gray > t, 255, 0).astype(np.uint8)
    return binary, t


def binarize_otsu_inv_custom(gray):
    t = otsu_threshold_custom(gray)
    binary = np.where(gray > t, 0, 255).astype(np.uint8)
    return binary, t


def _morph_shift(binary, kernel_size, op): #реализует эрозию (min) и дилатацию (max) через сдвиги.
    kh, kw = kernel_size
    ph, pw = kh // 2, kw // 2
    fill = 255 if op == "min" else 0
    padded = np.pad(binary, ((ph, ph), (pw, pw)), mode="constant",
                    constant_values=fill)
    h, w = binary.shape
    if op == "min":
        out = np.full((h, w), 255, dtype=np.uint8)
        for i in range(kh):
            for j in range(kw):
                out = np.minimum(out, padded[i:i + h, j:j + w])
    else:
        out = np.zeros((h, w), dtype=np.uint8)
        for i in range(kh):
            for j in range(kw):
                out = np.maximum(out, padded[i:i + h, j:j + w])
    return out


def erode_custom(binary, kernel_size=(3, 3)):
    return _morph_shift(binary, kernel_size, "min")


def dilate_custom(binary, kernel_size=(3, 3)):
    return _morph_shift(binary, kernel_size, "max")


def morphological_close_custom(binary, kernel_size=(3, 3)):
    return erode_custom(dilate_custom(binary, kernel_size), kernel_size)


def morphological_open_custom(binary, kernel_size=(3, 3)):
    return dilate_custom(erode_custom(binary, kernel_size), kernel_size)


def histogram_stretch_custom(gray):
    gmin, gmax = int(gray.min()), int(gray.max())
    if gmax == gmin:
        return gray.copy()
    out = (gray.astype(np.float32) - gmin) * 255.0 / (gmax - gmin)
    return np.clip(out, 0, 255).astype(np.uint8)


def nearest_resize_custom(img, new_w, new_h):
    h, w = img.shape[:2]
    row_idx = (np.arange(new_h) * h / new_h).astype(np.int32)
    col_idx = (np.arange(new_w) * w / new_w).astype(np.int32)
    if img.ndim == 2:
        return img[row_idx][:, col_idx]
    return img[row_idx][:, col_idx, :]