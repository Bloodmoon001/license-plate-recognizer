"""Валидация распознанного номера."""

import re

RU_MAIN_PATTERN = re.compile(r"^[ABEKMHOPCTYX]\d{3}[ABEKMHOPCTYX]{2}$")
RU_REGION_PATTERN = re.compile(r"^\d{2,3}$")

VALID_RU_REGIONS = {
    "01","02","03","04","05","06","07","08","09",
    "10","11","12","13","14","15","16","17","18","19",
    "20","21","22","23","24","25","26","27","28","29",
    "30","31","32","33","34","35","36","37","38","39",
    "40","41","42","43","44","45","46","47","48","49",
    "50","51","52","53","54","55","56","57","58","59",
    "60","61","62","63","64","65","66","67","68","69",
    "70","71","72","73","74","75","76","77","78","79",
    "80","81","82","83","84","85","86","87","88","89",
    "90","91","92","93","94","95","96","97","98","99",
    "102","103","116","123","124","125","126","127",
    "128","129","130","131","132","133","134","135",
    "136","137","138","139","140","142","143","146",
    "147","148","149","150","152","154","156","157",
    "159","161","163","164","166","168","170","173",
    "174","177","178","179","180","181","182","183",
    "184","186","187","188","190","193","194","195",
    "196","197","198","199","750","777","799",
}


def validate_ru_plate(text):
    if not text:
        return False, "", 0.0, "Пустая строка"

    text = text.upper().strip()
    
    # Если распозналось меньше 6 символов — это точно мусор
    if len(text) < 6:
        return False, text, 0.1, "Слишком коротко"

    # Берем первые 6 символов как основную часть
    main = text[:6]
    region = text[6:] if len(text) >= 8 else ""

    notes = []
    confidence = 0.0
    main_valid = False

    # Проверяем основную часть (Буква-Цифра-Цифра-Цифра-Буква-Буква)
    if RU_MAIN_PATTERN.match(main):
        confidence += 0.65
        notes.append("Основная часть: ОК")
        main_valid = True
    else:
        if (len(main) == 6
                and main[0].isalpha()
                and all(c.isdigit() for c in main[1:4])
                and all(c.isalpha() for c in main[4:6])):
            confidence += 0.50
            notes.append("Основная часть: формат верный")
            main_valid = True
        else:
            notes.append("Основная часть: формат нарушен")

    # Если основная часть валидна, но региона нет — разрешаем (для фото с несколькими машинами)
    if main_valid and not region:
        return True, text, max(0.75, confidence), "Распознана только основная часть (регион отсутствует)"

    # Проверяем регион
    if region:
        if not region.isdigit():
            notes.append(f"Регион '{region}': содержит не-цифры")
        elif RU_REGION_PATTERN.match(region):
            confidence += 0.20
            if region in VALID_RU_REGIONS:
                confidence += 0.15
                notes.append(f"Регион {region}: валидный")
            else:
                notes.append(f"Регион {region}: неизвестный код")
        else:
            notes.append("Регион: формат нарушен")
    else:
        confidence += 0.10
        notes.append("Регион отсутствует")

    confidence = min(1.0, confidence)
    
    # Если основная часть валидна, ставим True, даже если регион с ошибкой
    is_valid = main_valid and confidence >= 0.65
    
    return is_valid, text, confidence, "; ".join(notes)


def format_for_display(text, with_space=True):
    if not text:
        return ""
    if len(text) >= 8 and with_space:
        return f"{text[:6]} {text[6:]}"
    return text