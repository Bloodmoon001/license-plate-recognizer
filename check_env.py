import cv2
import numpy as np
import pytesseract
import skimage
import matplotlib

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Tesseract:", pytesseract.get_tesseract_version())
print("skimage:", skimage.__version__)
print("matplotlib:", matplotlib.__version__)

# Проверка OpenCV на реальной задаче
img = np.zeros((100, 300, 3), dtype=np.uint8)
cv2.rectangle(img, (50, 30), (250, 70), (255, 255, 255), -1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
print("Контуры найдены:", len(cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]))
print("\n✅ Окружение готово к работе!")