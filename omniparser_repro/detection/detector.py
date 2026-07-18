"""
增强版检测器 - 添加 OCR 文本区域的候选框
"""
import numpy as np


class EnhancedDetector:
    """在边缘检测基础上增加文本区域嗅探"""

    def __init__(self, base_detector):
        self.base = base_detector

    def detect(self, image: np.ndarray) -> list:
        h, w = image.shape[:2]
        detections = self.base.detect(image)

        # 灰度化
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy()
        gray = gray.astype(np.float32)

        # MSER-like: 寻找稳定的低强度区域（文本候选）
        _, binary = cv2_threshold_inv(gray, 0.3)
        binary = binary.astype(np.uint8) * 255

        # 形态学膨胀连接相邻字符
        text_kernel = np.ones((1, 5), dtype=np.uint8)
        dilated = dilate(binary, text_kernel)

        # 连通域
        labels = connected_components(dilated)
        for label_id in range(1, labels.max() + 1):
            ys, xs = np.where(labels == label_id)
            if len(ys) < 30:
                continue
            x1, y1 = xs.min(), ys.min()
            x2, y2 = xs.max(), ys.max()
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 5 or bh > h * 0.15:
                continue
            # 去重
            new_box = [float(x1), float(y1), float(x2), float(y2)]
            overlaps = False
            for d in detections:
                if bbox_iou(new_box, d["bbox"]) > 0.5:
                    overlaps = True
                    break
            if not overlaps:
                detections.append({
                    "bbox": new_box,
                    "label": "text_region",
                    "confidence": 0.4,
                    "class_id": -1,
                    "source": "text_hint",
                })

        return detections


def bbox_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0


def cv2_threshold_inv(gray: np.ndarray, thresh_ratio: float) -> tuple:
    thresh_val = gray.max() * thresh_ratio
    binary = (gray < thresh_val).astype(np.uint8)
    return None, binary


def dilate(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    p = np.pad(img, ((ph, ph), (pw, pw)), mode="constant")
    r = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            r[i, j] = np.max(p[i:i+kh, j:j+kw] * kernel)
    return r


def connected_components(binary: np.ndarray) -> np.ndarray:
    """简易连通域标记"""
    from . import UIDetector
    return UIDetector._connected_components(binary)

