import cv2
import numpy as np
import pytesseract
from collections import Counter

from . import config
from . import custom_ops


# Приводит вырезанную пластину к черно-белому виду (использует собственные методы)
def _binarize_otsu(plate_bgr, upscale=2):
    gray = custom_ops.to_grayscale_custom(plate_bgr)
    if upscale != 1:
        h, w = gray.shape
        gray = cv2.resize(gray, (w * upscale, h * upscale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    binary, _ = custom_ops.binarize_otsu_custom(gray)
    return binary


# Альтернативная предобработка (адаптивный порог, для сравнения)
def preprocess_for_ocr(plate_bgr):
    gray = custom_ops.to_grayscale_custom(plate_bgr)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=31, C=10)


# Очищает текст от мусора, оставляя только буквы и цифры
def clean_text(text):
    text = text.upper().replace(" ", "").replace("\n", "").replace("\t", "")
    allowed = set("ABEKMHOPCTYX0123456789")
    return "".join(c for c in text if c in allowed)


# Ищет вертикальную границу между основной частью и кодом региона (по пустому промежутку)
def find_split_column(plate_bgr, search_from=0.55, search_to=0.92):
    gray = custom_ops.to_grayscale_custom(plate_bgr)
    thresh, _ = custom_ops.binarize_otsu_inv_custom(gray)
    thresh = custom_ops.morphological_open_custom(thresh, (2, 2))

    h, w = thresh.shape
    y1, y2 = int(h * 0.15), int(h * 0.85)
    band = thresh[y1:y2, :]
    h_band = y2 - y1

    projection = np.sum(band, axis=0) / 255.0
    empty_thresh = 0.10 * h_band

    x_start, x_end = int(w * search_from), int(w * search_to)
    best_start, best_len = None, 0
    in_gap, gap_start, gap_len = False, 0, 0

    for x in range(x_start, x_end):
        if projection[x] < empty_thresh:
            if not in_gap:
                in_gap, gap_start, gap_len = True, x, 1
            else:
                gap_len += 1
        else:
            if in_gap and gap_len > best_len:
                best_len, best_start = gap_len, gap_start
            in_gap, gap_len = False, 0

    if in_gap and gap_len > best_len:
        best_len, best_start = gap_len, gap_start

    if best_start is None or best_len < 4:
        return int(w * 0.72)
    offset = max(4, best_len // 4)
    return min(w - 5, best_start + offset)


# Оценивает, насколько распознанный текст похож на правильный формат (Буква-3Цифры-2Буквы)
def _format_score_ru_main(text):
    if not text:
        return 0.0
    score = 0.0
    if len(text) == 6:
        score += 0.4
    elif len(text) in (5, 7):
        score += 0.15
    if len(text) >= 1 and text[0].isalpha():
        score += 0.15
    if len(text) >= 4 and all(c.isdigit() for c in text[1:4]):
        score += 0.25
    if len(text) >= 6 and all(c.isalpha() for c in text[4:6]):
        score += 0.15
    return score


# Исправляет типичные ошибки OCR (например, путаницу О и 0)
def fix_ru_plate_format(text):
    if len(text) < 6:
        return text
    digit_to_letter = {"0": "O", "1": "T", "3": "З", "4": "A", "5": "S", "6": "G", "8": "B"}
    letter_to_digit = {"O": "0", "З": "3", "B": "8", "S": "5", "G": "6", "T": "7", "I": "1", "О": "0", "Q": "0", "D": "0", "U": "0", "Z": "2"}
    chars = list(text)
    for i in [0, 4, 5]:
        if i < len(chars) and chars[i].isdigit():
            chars[i] = digit_to_letter.get(chars[i], chars[i])
    for i in [1, 2, 3] + list(range(6, len(chars))):
        if i < len(chars) and chars[i].isalpha():
            chars[i] = letter_to_digit.get(chars[i], chars[i])
    return "".join(chars)


# Распознает основную часть номера, перебирая разные настройки Tesseract (PSM, языки, масштаб)
def recognize_main_part_robust(main_bgr):
    results = []
    configs = [
        ("--psm 7 -c tessedit_char_whitelist=ABEKMHOPCTYX0123456789", "rus+eng"),
        ("--psm 8 -c tessedit_char_whitelist=ABEKMHOPCTYX0123456789", "rus+eng"),
        ("--psm 7", "rus"),
        ("--psm 8", "eng"),
        ("--psm 7 -c tessedit_char_whitelist=ABEKMHOPCTYX0123456789", "eng"),
    ]
    for upscale in [1, 2, 3]:
        binary = _binarize_otsu(main_bgr, upscale=upscale)
        for cfg, lang in configs:
            try:
                raw = pytesseract.image_to_string(binary, lang=lang, config=cfg)
            except Exception:
                continue
            text = clean_text(raw)
            results.append((_format_score_ru_main(text), text, upscale, cfg, lang))
    results.sort(key=lambda r: r[0], reverse=True)
    if not results:
        return "", []
    return results[0][1], results[:5]


# Очищает область региона от артефактов (рамка, надпись RUS) с помощью компонент связности
def _clean_region_components(region_bgr):
    gray = custom_ops.to_grayscale_custom(region_bgr)
    thresh, _ = custom_ops.binarize_otsu_inv_custom(gray)
    h, w = thresh.shape
    top = thresh[:int(h * 0.65), :].copy()
    num, labels, stats, _ = cv2.connectedComponentsWithStats(top, 8)
    if num <= 1:
        cleaned = 255 - thresh
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    comps = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        comps.append((x, y, cw, ch, area, i))
    if not comps:
        cleaned = 255 - thresh
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    heights = [c[3] for c in comps]
    max_h = max(heights)
    big = [c for c in comps if c[3] > 0.5 * max_h]
    if not big:
        cleaned = 255 - thresh
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    median_h = int(np.median([c[3] for c in big]))
    median_w = int(np.median([c[2] for c in big]))

    cleaned_top = top.copy()
    for x, y, cw, ch, area, idx in comps:
        is_artifact = (ch < 0.55 * median_h) or (cw < 0.25 * median_w)
        if is_artifact:
            cleaned_top[labels == idx] = 0

    full = thresh.copy()
    full[:top.shape[0], :] = cleaned_top
    full = 255 - full
    return cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)


# Распознает регион (только цифры) с голосованием (выбирает самый частый результат)
def _recognize_region_robust(region_bgr):
    h, w = region_bgr.shape[:2]
    region_top = region_bgr[:int(h * 0.60), :]
    region_clean = _clean_region_components(region_top)

    configs = [
        ("--psm 7 -c tessedit_char_whitelist=0123456789", "eng"),
        ("--psm 8 -c tessedit_char_whitelist=0123456789", "eng"),
        ("--psm 13 -c tessedit_char_whitelist=0123456789", "eng"),
        ("--psm 6 -c tessedit_char_whitelist=0123456789", "eng"),
    ]
    raw_digits = []
    for upscale in [2, 3, 4]:
        binary = _binarize_otsu(region_clean, upscale=upscale)
        binary = custom_ops.morphological_close_custom(binary, (3, 3))
        for cfg, lang in configs:
            try:
                raw = pytesseract.image_to_string(binary, lang=lang, config=cfg)
            except Exception:
                continue
            raw = raw.upper()
            for wrong, right in [("E", "6"), ("O", "0"), ("S", "5"), ("B", "8"), ("Z", "2"), ("G", "6"), ("A", "4"), ("T", "7"), ("I", "1")]:
                raw = raw.replace(wrong, right)
            digits = "".join(c for c in raw if c.isdigit())
            if digits:
                raw_digits.append(digits)

    if not raw_digits:
        return ""
    counter = Counter(raw_digits)
    two = [(cnt, d) for d, cnt in counter.items() if len(d) == 2]
    if two:
        two.sort(reverse=True)
        return two[0][1]
    three = [(cnt, d) for d, cnt in counter.items() if len(d) == 3]
    if three:
        three.sort(reverse=True)
        return three[0][1]
    return counter.most_common(1)[0][0]


# Главная функция распознавания: делит номер на 2 части и склеивает результат
def recognize_ru_plate(plate_bgr, split_x=None):
    h, w = plate_bgr.shape[:2]
    if split_x is None:
        split_x = find_split_column(plate_bgr)
    split_x = max(5, min(w - 5, split_x))

    main = plate_bgr[:, :split_x]
    right = plate_bgr[:, split_x:]

    text_main, candidates = recognize_main_part_robust(main)
    text_main = fix_ru_plate_format(text_main)
    text_region = _recognize_region_robust(right)
    if len(text_region) > 3:
        text_region = text_region[-3:]

    full_text = text_main + text_region

    region_top = right[:int(right.shape[0] * 0.60), :]
    region_clean = _clean_region_components(region_top)

    debug = {
        "split_x": split_x,
        "main_img": main,
        "region_img": right,
        "region_clean": region_clean,
        "binary_main": _binarize_otsu(main, upscale=2),
        "binary_region": _binarize_otsu(region_clean, upscale=2),
        "text_main": text_main,
        "text_region": text_region,
        "candidates": candidates,
    }
    return full_text, debug


# Альтернативное распознавание всей пластины целиком (без деления на зоны)
def recognize_plate(plate_bgr, mode="otsu"):
    if mode == "raw":
        gray = custom_ops.to_grayscale_custom(plate_bgr)
        h, w = gray.shape
        processed = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    elif mode == "otsu":
        processed = _binarize_otsu(plate_bgr, upscale=2)
    else:
        processed = preprocess_for_ocr(plate_bgr)

    raw = pytesseract.image_to_string(processed, lang=config.TESS_LANG, config=config.TESS_CONFIG)
    return clean_text(raw), raw


# Нарезает бинарную пластину на отдельные символы по вертикальной проекции
def segment_characters(plate_bgr):
    gray = custom_ops.to_grayscale_custom(plate_bgr)
    thresh, _ = custom_ops.binarize_otsu_inv_custom(gray)
    thresh = custom_ops.morphological_open_custom(thresh, (2, 2))
    h, w = thresh.shape
    projection = np.sum(thresh, axis=0) / 255.0
    thresh_val = 0.03 * h
    chars, in_char, start = [], False, 0
    for x in range(w):
        val = projection[x]
        if val > thresh_val and not in_char:
            in_char, start = True, x
        elif val <= thresh_val and in_char:
            in_char = False
            if x - start >= 5:
                chars.append(thresh[:, start:x])
    if in_char and w - start >= 5:
        chars.append(thresh[:, start:])
    return chars


# Распознавание посимвольно (фоллбэк, если не удалось прочитать номер целиком)
def recognize_by_segments(plate_bgr):
    chars = segment_characters(plate_bgr)
    results = []
    for char_img in chars:
        char_img = cv2.resize(char_img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        char_img = cv2.copyMakeBorder(char_img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
        raw = pytesseract.image_to_string(char_img, lang=config.TESS_LANG, config="--psm 10 -c tessedit_char_whitelist=ABEKMHOPCTYX0123456789")
        cleaned = clean_text(raw)
        if cleaned:
            results.append(cleaned[0])
    return "".join(results), chars


# Возвращает промежуточные изображения для отладки (grayscale и бинаризацию)
def visualize_ocr_steps(plate_bgr, mode="otsu"):
    if mode == "otsu":
        processed = _binarize_otsu(plate_bgr, upscale=2)
    else:
        processed = preprocess_for_ocr(plate_bgr)
    gray = custom_ops.to_grayscale_custom(plate_bgr)
    return {"gray": gray, "processed": processed}