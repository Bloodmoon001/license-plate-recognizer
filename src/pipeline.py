import cv2
import numpy as np

from . import preprocess
from . import detector
from . import rectifier
from . import recognizer
from . import validator


class LicensePlatePipeline:
    def __init__(self,
                 detection_method="auto",
                 recognition_mode="split",
                 pad_x_ratio=0.20,
                 pad_y_ratio=0.10,
                 top_k=20,
                 filter_short=True,
                 min_confidence=0.3):
        self.detection_method = detection_method
        self.recognition_mode = recognition_mode
        self.pad_x_ratio = pad_x_ratio
        self.pad_y_ratio = pad_y_ratio
        self.top_k = top_k
        self.filter_short = filter_short
        self.min_confidence = min_confidence

    def process(self, img_bgr):
        if img_bgr is None:
            return []

        img_r, gray = preprocess.preprocess(img_bgr)
        scale = img_r.shape[1] / img_bgr.shape[1] if img_bgr.shape[1] > 0 else 1.0

        candidates = detector.detect(img_r, gray, method=self.detection_method)
        if not candidates:
            return []

        results = []
        for cand in candidates[:self.top_k]:
            x, y, w, h, det_score = cand

            # УБРАЛИ фильтр от водяных знаков, чтобы не терять правые номера

            expanded = rectifier.expand_bbox(
                cand, img_r.shape,
                pad_x_ratio=self.pad_x_ratio,
                pad_y_ratio=self.pad_y_ratio)

            plate = rectifier.rectify_simple(img_r, expanded)
            if plate is None or plate.size == 0:
                continue

            if self.recognition_mode == "split":
                text, dbg = recognizer.recognize_ru_plate(plate)
            else:
                text, _ = recognizer.recognize_plate(plate, mode="otsu")

            is_valid, cleaned, conf, notes = validator.validate_ru_plate(text)

            # Если split не дал результата, пробуем посимвольно
            if not is_valid:
                text_seg, _ = recognizer.recognize_by_segments(plate)
                is_valid_seg, cleaned_seg, conf_seg, notes_seg = validator.validate_ru_plate(text_seg)
                if is_valid_seg:
                    text = cleaned_seg
                    is_valid = True
                    conf = conf_seg
                    notes = notes_seg + " (по символам)"

            display = validator.format_for_display(cleaned or text)

            # Смягченный фильтр: пропускаем даже невалидные, если длина >= 6 (чтобы показать второй номер оранжевым)
            if not is_valid and self.filter_short:
                if len(text) < 6 or conf < self.min_confidence:
                    continue

            inv = 1.0 / scale
            bbox_orig = (int(x * inv), int(y * inv), int(w * inv), int(h * inv))
            ex, ey, ew, eh = expanded
            expanded_orig = (int(ex * inv), int(ey * inv), int(ew * inv), int(eh * inv))

            results.append({
                "bbox": bbox_orig,
                "expanded_bbox": expanded_orig,
                "plate_img": plate,
                "text": cleaned or text,
                "text_raw": text,
                "display": display,
                "valid": is_valid,
                "confidence": conf,
                "notes": notes,
                "det_score": det_score,
            })

        results.sort(key=lambda r: (r["valid"], r["confidence"]), reverse=True)
        return results

    def process_best(self, img_bgr):
        results = self.process(img_bgr)
        return results[0] if results else None

    def draw(self, img_bgr, results, show_confidence=True):
        vis = img_bgr.copy()
        if not results:
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (vis.shape[1], 90), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)
            cv2.putText(vis, "Номерные знаки не обнаружены", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
            return vis
            
        for i, r in enumerate(results):
            x, y, w, h = r["bbox"]
            color = (0, 255, 0) if r["valid"] else (0, 165, 255) # Зеленый или Оранжевый
            thickness = 3 if i == 0 else 2
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
            
            label = r["display"]
            if show_confidence:
                label += f" ({r['confidence']:.2f})"
                
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(vis, (x, y - th - 16), (x + tw + 8, y), (0, 0, 0), -1)
            cv2.putText(vis, label, (x + 4, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        return vis

    def process_and_draw(self, img_bgr):
        results = self.process(img_bgr)
        vis = self.draw(img_bgr, results)
        return vis, results