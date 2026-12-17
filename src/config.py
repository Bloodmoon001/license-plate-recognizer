from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
MODELS_DIR = DATA_DIR / "models"

MIN_PLATE_ASPECT = 2.0   
MAX_PLATE_ASPECT = 6.5   # Сузили рамки, чтобы не ловить бампера
MIN_PLATE_AREA = 1000    
MAX_PLATE_AREA = 100000

# Ужесточили порог S (насыщенности), чтобы белый кузов машины не попадал в маску
WHITE_LOW = (0, 0, 180)
WHITE_HIGH = (180, 40, 255) 

TESS_CONFIG = "--psm 7 -c tessedit_char_whitelist=ABEKMHOPCTYX0123456789"
TESS_LANG = "rus+eng"