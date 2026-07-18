"""
UI 元素检测模块 - 纯 numpy 行扫描方案（零依赖）
"""
import numpy as np
from typing import List


class UIDetector:
    """纯 numpy UI 检测器 — 基于行扫描的快速版本

    原理：
    1. 灰度 + 梯度 → 边缘图
    2. 逐行扫描合并水平边缘段
    3. 合并垂直方向重叠的段 → 连通域
    4. 提取边界框
    """

    def __init__(self, conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45,
                 imgsz: int = 640):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> List[dict]:
        h, w = image.shape[:2]

        # 1. 灰度化（向量化）
        gray = (np.dot(image[..., :3], [0.299, 0.587, 0.114])
                if image.ndim == 3 else image.copy()).astype(np.float32)

        # 2. Sobel 梯度（向量化切片，无 Python 循环）
        grad_x = np.abs(gray[:, 2:] - gray[:, :-2])
        grad_y = np.abs(gray[2:, :] - gray[:-2, :])
        grad_x_pad = np.pad(grad_x, ((0,0),(1,1)), mode="edge")
        grad_y_pad = np.pad(grad_y, ((1,1),(0,0)), mode="edge")
        magnitude = np.sqrt(grad_x_pad ** 2 + grad_y_pad ** 2)
        edge_map = (magnitude > 50).astype(np.uint8)

        # 3. 通过 A 在第一遍扫描中跟踪唯一的组件
        labels = np.zeros((h, w), dtype=np.int32)
        parent = {}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        next_label = 1
        for y in range(h):
            for x in range(w):
                if not edge_map[y, x]: continue
                n = []
                if y > 0 and labels[y-1, x] > 0: n.append(labels[y-1, x])
                if x > 0 and labels[y, x-1] > 0: n.append(labels[y, x-1])
                if not n:
                    labels[y, x] = next_label
                    parent[next_label] = next_label
                    next_label += 1
                else:
                    m = min(n)
                    labels[y, x] = m
                    for e in n:
                        if e != m: union(m, e)

        # 4. 压缩等价类
        new_ids = {}
        nl = 1
        for y in range(h):
            for x in range(w):
                if labels[y, x] > 0:
                    r = find(labels[y, x])
                    if r not in new_ids:
                        new_ids[r] = nl
                        nl += 1
                    labels[y, x] = new_ids[r]

        # 5. 提取边界框
        elements = []
        for label_id in range(1, nl):
            ys, xs = np.where(labels == label_id)
            if len(ys) == 0: continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            bw, bh = x2 - x1, y2 - y1
            y1_i, y2_i = int(y1), int(y2)
            x1_i, x2_i = int(x1), int(x2)
            if bw < 12 or bh < 8: continue
            if bw > w * 0.9 or bh > h * 0.9: continue
            mean_gray = float(gray[y1_i:y2_i+1, x1_i:x2_i+1].mean())

            label = self._classify_region(bw, bh, bw*bh, mean_gray, w, h)
            conf = float(min(0.95, 0.25 + 0.003 * np.sqrt(bw * bh)))

            elements.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "label": label,
                "confidence": conf,
                "class_id": -1,
                "source": "edge",
            })

        return elements

    def detect_and_filter_ui(self, image):
        return self.detect(image)

    @staticmethod
    def _classify_region(bw, bh, area, mean_intensity, img_w, img_h):
        ratio = bw / max(bh, 1)
        area_ratio = area / (img_w * img_h)
        if ratio > 8 or ratio < 0.15: return "separator"
        if 0.8 < ratio < 1.3 and area_ratio < 0.05: return "icon"
        if 1.5 < ratio < 6 and bh < img_h * 0.08: return "button"
        if area_ratio > 0.1: return "panel"
        return "region"

