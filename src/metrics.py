# src/metrics.py
"""
Метрики качества распознавания.

Нормализация символов: визуально эквивалентные кириллица/латиница
приводятся к латинице — иначе А333МО99 и A333MO99 считаются разными.
"""

NORMALIZE_MAP = {
    # Кириллица → латиница (визуальные аналоги для номеров РФ)
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "У": "Y", "Х": "X",
    "а": "A", "в": "B", "е": "E", "к": "K", "м": "M",
    "н": "H", "о": "O", "р": "P", "с": "C", "т": "T",
    "у": "Y", "х": "X",
    "З": "3", "з": "3",
}


def normalize_plate(text):
    """Нормализует номер для сравнения."""
    if not text:
        return ""
    text = text.upper().strip()
    result = []
    for c in text:
        c_norm = NORMALIZE_MAP.get(c, c)
        if c_norm.isalnum():
            result.append(c_norm)
    return "".join(result)


def levenshtein(s1, s2):
    """Расстояние Левенштейна между строками."""
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(
                prev[j + 1] + 1,
                curr[j] + 1,
                prev[j] + (c1 != c2)
            ))
        prev = curr
    return prev[-1]


def cer(pred, gt):
    """Character Error Rate."""
    if not gt:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, gt) / len(gt)


def match_plates(pred_list, gt_list, max_cer=0.25):
    """
    Сопоставляет предсказанные номера с эталонными.

    Возвращает:
        matched : int — сколько эталонных номеров найдено
        cer_list : list of float — CER для каждого совпадения
    """
    pred_norm = [normalize_plate(p) for p in pred_list]
    gt_norm = [normalize_plate(g) for g in gt_list]

    matched = 0
    cer_list = []
    used_pred = set()

    for gt in gt_norm:
        best_cer = 1.0
        best_idx = None
        for i, pred in enumerate(pred_norm):
            if i in used_pred:
                continue
            c = cer(pred, gt)
            if c < best_cer:
                best_cer = c
                best_idx = i
        if best_idx is not None and best_cer <= max_cer:
            matched += 1
            used_pred.add(best_idx)
            cer_list.append(best_cer)
        else:
            cer_list.append(1.0)

    return matched, cer_list