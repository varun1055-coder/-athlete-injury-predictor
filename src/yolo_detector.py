"""
YOLO-based person detector with graceful fallback to OpenCV HOG.

- Preferred: ultralytics.YOLO (v8/v11). Returns person boxes in xyxy pixel coords.
- Fallback: cv2.HOGDescriptor people detector if ultralytics isn't available.

Usage:
    det = get_person_detector()
    boxes = det.detect(frame)  # List[Tuple[x1,y1,x2,y2]]
"""
from __future__ import annotations
from typing import List, Tuple

import cv2


class BasePersonDetector:
    def detect(self, frame) -> List[Tuple[int, int, int, int]]:
        raise NotImplementedError


class HOGPersonDetector(BasePersonDetector):
    def __init__(self, stride: int = 8):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.stride = stride

    def detect(self, frame):
        # Returns (x, y, w, h). We'll convert to xyxy
        rects, _ = self.hog.detectMultiScale(frame, winStride=(self.stride, self.stride))
        boxes = []
        for (x, y, w, h) in rects:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
        return boxes


class YOLOUltralyticsDetector(BasePersonDetector):
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.5, classes: Tuple[int, ...] | None = (0,)):
        self.conf = float(conf)
        self.classes = classes
        self.fallback = HOGPersonDetector()
        self.model = None
        try:
            from ultralytics import YOLO  # type: ignore
            self.model = YOLO(model_name)
        except Exception:
            # Leave model=None to indicate fallback usage
            self.model = None

    def detect(self, frame):
        # If YOLO unavailable or errors occur, use fallback HOG
        if self.model is None:
            return self.fallback.detect(frame)
        try:
            results = self.model.predict(source=frame, conf=self.conf, verbose=False)
            boxes = []
            if not results:
                return boxes
            r0 = results[0]
            # r0.boxes: tensor [N, 6] (xyxy + conf + cls)
            try:
                for b in r0.boxes:
                    cls_id = int(b.cls.item()) if hasattr(b, "cls") else None
                    if self.classes is not None and cls_id not in self.classes:
                        continue
                    xyxy = b.xyxy[0].tolist()
                    x1, y1, x2, y2 = [int(v) for v in xyxy[:4]]
                    boxes.append((x1, y1, x2, y2))
            except Exception:
                # Fallback parse for different ultralytics versions
                try:
                    for row in r0.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = row[:4]
                        boxes.append((int(x1), int(y1), int(x2), int(y2)))
                except Exception:
                    pass
            return boxes
        except Exception:
            # On any runtime error (e.g., NumPy ABI), fallback detector
            return self.fallback.detect(frame)


def get_person_detector(prefer_yolo: bool = True) -> BasePersonDetector:
    if prefer_yolo:
        try:
            det = YOLOUltralyticsDetector()
            # If YOLO failed to init, it will fallback internally, still safe to return
            return det
        except Exception:
            pass
    return HOGPersonDetector()
