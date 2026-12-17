# Automatic License Plate Recognition (ALPR) — Python / OpenCV / Tesseract

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![Tesseract](https://img.shields.io/badge/Tesseract-5.4-orange)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-red)

A desktop application for automatic detection and recognition of Russian license plates on images and video streams. Built with Python, OpenCV, Tesseract OCR and PyQt5, including hand-written implementations of core Digital Image Processing operations.

---

## ✨ Features

- **Image & video input** — load JPG/PNG images, MP4/AVI video files, or use a webcam.
- **Multi-method detection** — morphological analysis, HSV color segmentation, and Haar cascade, combined via Non-Maximum Suppression.
- **Automatic plate cropping & deskewing** — expanded bounding box and perspective alignment.
- **Smart OCR** — Russian plate structure-aware recognition: main part + region code separately.
- **Format validation** — regex-based check of plate format and region codes with confidence scoring.
- **Multi-plate support** — handles scenes with several vehicles.
- **GUI** — PyQt5 interface with parameter controls and detection log.
- **Metrics** — Precision / Recall / F1 / CER evaluation on a labeled test set.

---

## 🧠 Methods

The pipeline is fully classical (no deep learning for detection):

| Stage | Method |
|-------|--------|
| Preprocessing | Grayscale, CLAHE, Bilateral filter |
| Detection | Sobel + Otsu + Morphology, HSV segmentation, Haar cascade |
| Rectification | Bounding-box expansion + crop + resize |
| Recognition | Tesseract OCR (PSM configs, whitelist), split into main part and region |
| Validation | Regex + region code check + confidence score |

**Own implementations** of core DIP operations are in `src/custom_ops.py`:
- Grayscale conversion (ITU-R BT.601)
- 2D convolution
- Sobel operator
- Gaussian blur
- Otsu thresholding
- Binarization (direct / inverse)
- Erosion, dilation, morphological open/close
- Histogram stretching
- Nearest-neighbor resize

---

## 📁 Project Structure

```text
LicensePlateRecognizer/
├── data/
│   ├── input/          # test images
│   ├── output/         # results
│   └── models/         # haarcascade_russian_plate_number.xml
├── src/
│   ├── config.py       # constants and thresholds
│   ├── preprocess.py   # image preprocessing
│   ├── detector.py     # plate detection (morph, HSV, Haar)
│   ├── rectifier.py    # bbox expansion & cropping
│   ├── recognizer.py   # OCR logic (Tesseract)
│   ├── validator.py    # format validation
│   ├── pipeline.py     # unified pipeline
│   ├── custom_ops.py   # hand-written DIP operations
│   ├── metrics.py      # Precision/Recall/CER
│   └── io_utils.py     # unicode-safe read/write
├── gui/
│   └── app.py          # PyQt5 interface
├── main.py             # CLI entry point
├── run_gui.py          # GUI entry point
├── test_metrics.py     # evaluation script
├── requirements.txt
└── README.md

```

##  🚀 Installation

1. Клонирование репозитория / Clone the repository

```text
git clone https://github.com/BloodMoon001/license-plate-recognizer.git
cd license-plate-recognizer

```
2. Create virtual environment

```text
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Linux / macOS

```

3. Install dependencies

```text
pip install -r requirements.txt
```

4. Install Tesseract OCR
- Windows: download from UB-Mannheim and install with Russian language pack.

- Linux: sudo apt install tesseract-ocr tesseract-ocr-rus

- macOS: brew install tesseract tesseract-lang

Add Tesseract to PATH or set it in src/config.py:
```text
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

5. Download Haar cascade (optional)
Place haarcascade_russian_plate_number.xml into data/models/.

## 🖥️ Usage

**GUI mode**
```text
python run_gui.py
```
Then click "Open image" and select a test file.

**CLI mode**
```text
python main.py --source data/input/test1.jpg
python main.py --source data/input/test1.jpg --save
```

**Metrics evaluation**
```text
python test_metrics.py
```

## 📊 Results

Test set: 10 images (6 with Russian plates, 4 without plates).

| Metric | Value |
| :--- | :--- |
| Precision | 1.00 |
| Recall | 0.50 |
| F1-score | 0.67 |
| Avg CER | 0.53 |

**Precision = 1.0** means no false positives — every plate marked valid is indeed a plate.  
**Recall = 0.5** is limited by small, angled, or low-contrast plates — a known limitation of classical DIP approaches.

## ⚠️ Limitations
- Supports only Russian plate format (А123ВС 77) — foreign plates are rejected by the validator.

- Small plates (<1.5% of image area) and steep shooting angles reduce recall.

- OCR quality depends on plate condition (glare, dirt, low contrast).

Possible improvements: replace morphological detector with YOLOv8 and Tesseract with CRNN for higher accuracy.

## 📄 License
**MIT License — free to use for educational and personal projects.**

# Автоматическое распознавание автомобильных номеров (ALPR)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![Tesseract](https://img.shields.io/badge/Tesseract-5.4-orange)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-red)

Настольное приложение для автоматического обнаружения и распознавания российских автомобильных номеров на изображениях и видеопотоке. Реализовано на Python с использованием OpenCV, Tesseract OCR и PyQt5. Включает собственные реализации базовых операций цифровой обработки изображений.

---

## Возможности

- **Ввод изображений и видео** — загрузка JPG/PNG, MP4/AVI или работа с веб-камерой.
- **Комбинированная детекция** — морфологический анализ, HSV-сегментация и каскад Хаара, объединяемые через NMS.
- **Автоматическое выпрямление** — расширение bbox и перспективное выравнивание.
- **Умное распознавание (OCR)** — раздельное распознавание основной части и кода региона.
- **Валидация формата** — проверка регулярным выражением и по списку кодов регионов РФ.
- **Поддержка нескольких номеров** — обработка сцен с несколькими автомобилями.
- **Графический интерфейс** — PyQt5 с настройкой параметров и журналом распознаваний.
- **Метрики** — Precision / Recall / F1 / CER на размеченном наборе.

---

## Методы

Пайплайн полностью классический (без нейросетей для детекции):

| Этап | Метод |
| :--- | :--- |
| Предобработка | Grayscale, CLAHE, билатеральный фильтр |
| Детекция | Sobel + Otsu + морфология, HSV-сегментация, каскад Хаара |
| Выпрямление | Расширение bbox + вырезание + ресайз |
| Распознавание | Tesseract OCR (PSM, whitelist), разделение на основную часть и регион |
| Валидация | Регулярные выражения + проверка кода региона + уверенность |

Собственные реализации базовых операций ЦОИ находятся в `src/custom_ops.py`:
- Перевод в оттенки серого (ITU-R BT.601)
- 2D-свёртка
- Оператор Собеля
- Размытие по Гауссу
- Метод Оцу
- Бинаризация (прямая и инверсная)
- Эрозия, дилатация, морфологическое открытие/закрытие
- Растяжение гистограммы
- Масштабирование методом ближайшего соседа

---

## Структура проекта

```text
LicensePlateRecognizer/
├── data/
│   ├── input/          # тестовые изображения
│   ├── output/         # результаты
│   └── models/         # haarcascade_russian_plate_number.xml
├── src/
│   ├── config.py       # константы и пороги
│   ├── preprocess.py   # предобработка
│   ├── detector.py     # детекция (morph, HSV, Haar)
│   ├── rectifier.py    # выпрямление
│   ├── recognizer.py   # OCR
│   ├── validator.py    # валидация
│   ├── pipeline.py     # пайплайн
│   ├── custom_ops.py   # собственные операции ЦОИ
│   ├── metrics.py      # метрики
│   └── io_utils.py     # чтение/запись с поддержкой Unicode
├── gui/
│   └── app.py          # интерфейс PyQt5
├── main.py             # CLI
├── run_gui.py          # запуск GUI
├── test_metrics.py     # оценка качества
├── requirements.txt
└── README.md

```

## Установка
1. Клонирование репозитория
```text
git clone https://github.com/your-username/license-plate-recognizer.git
cd license-plate-recognizer
```

2. Создание виртуального окружения
```text
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate
```

3. Установка зависимостей
```text
pip install -r requirements.txt
```

4. Установка Tesseract OCR
- Windows: скачать с UB-Mannheim и установить с языковым пакетом Russian.

- Linux: sudo apt install tesseract-ocr tesseract-ocr-rus

- macOS: brew install tesseract tesseract-lang

Добавить Tesseract в PATH или прописать в src/config.py:
```text
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

5. Загрузка каскада Хаара (опционально)

Положить файл haarcascade_russian_plate_number.xml в папку data/models/.

## Использование

**GUI**
```text
python run_gui.py
```
Нажать «Открыть изображение» и выбрать файл из data/input/.

**CLI**
```text
python main.py --source data/input/test1.jpg
python main.py --source data/input/test1.jpg --save
```

**Оценка метрик**
```text
python test_metrics.py
```

## 📊 Результаты

Тестовый набор: 10 изображений (6 с российскими номерами, 4 без номеров).

| Метрика | Значение |
| :--- | :--- |
| Precision | 1.00 |
| Recall | 0.50 |
| F1-score | 0.67 |
| Средний CER | 0.53 |

**Precision = 1.0** — нет ложных срабатываний: каждый валидный номер действительно является номером.  
**Recall = 0.5** ограничен сложными случаями (мелкие, наклонные, низкоконтрастные номера).

## Ограничения
- Поддерживается только российский формат (А123ВС 77). Иностранные номера отсеиваются валидатором.

- Мелкие номера (<1.5% площади кадра) и съёмка под углом снижают полноту.

- Качество OCR зависит от состояния пластины (блики, грязь, контраст).

**Возможные улучшения:** замена морфологического детектора на YOLOv8, а Tesseract — на CRNN.

## Лицензия
MIT License — свободное использование в учебных и личных проектах.