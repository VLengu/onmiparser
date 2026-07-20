from typing import List, Optional
import numpy as np


class YOLODetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.25, iou_threshold=0.45, device="cpu", imgsz=640):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.imgsz = imgsz
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")
        self._model = YOLO(self.model_path)

    def detect(self, image):
        self._load_model()
        h, w = image.shape[:2]
        img_bgr = image[..., ::-1].copy()
        results = self._model(img_bgr, conf=self.conf_threshold, iou=self.iou_threshold, device=self.device, imgsz=self.imgsz, verbose=False)[0]
        elements = []
        if results.boxes is None:
            return elements
        names = results.names
        for det in results.boxes:
            x1, y1, x2, y2 = det.xxyx[0].tolist()
            cls_id = int(det.cls[0])
            conf = float(det.conf[0])
            x1 = max(0, min(w, x1))
            y1 = max(0, min(h, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            elements.append({"bbox": [x1, y1, x2, y2], "label": names.get(cls_id, "unknown"), "confidence": conf, "class_id": cls_id, "source": "yolo"})
        return elements

    def detect_and_filter_ui(self, image):
        return self.detect(image)
