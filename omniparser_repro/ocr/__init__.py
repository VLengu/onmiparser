"""
OCR 模块 — 可选依赖 EasyOCR，纯文本区域检测作为兜底
"""
from typing import List, Optional
import numpy as np


class OCREngine:
    """OCR 引擎。优先使用 EasyOCR（需安装），不可用时回退到基于连通域的文本区域检测（不返回文字内容）。"""

    def __init__(self, languages: list = None, min_size: int = 10,
                 confidence_threshold: float = 0.3,
                 paragraph: bool = False):
        self.languages = languages or ["ch_sim", "en"]
        self.min_size = min_size
        self.confidence_threshold = confidence_threshold
        self.paragraph = paragraph
        self._reader = None
        self._has_easyocr = False

    def _load_reader(self):
        if self._reader is None:
            try:
                import easyocr
                self._reader = easyocr.Reader(
                    self.languages, gpu=False, verbose=False)
                self._has_easyocr = True
            except ImportError:
                self._has_easyocr = False

    def extract_text(self, image: np.ndarray) -> List[dict]:
        """提取文本"""
        self._load_reader()
        if self._has_easyocr:
            return self._extract_with_easyocr(image)
        return self._extract_with_fallback(image)

    def _extract_with_easyocr(self, image: np.ndarray) -> List[dict]:
        results = self._reader.readtext(image, paragraph=self.paragraph)
        parsed = []
        for bbox_points, text, conf in results:
            if conf < self.confidence_threshold:
                continue
            pts = np.array(bbox_points, dtype=np.float32)
            x1, y1 = pts.min(axis=0).tolist()
            x2, y2 = pts.max(axis=0).tolist()
            if (x2 - x1) < self.min_size or (y2 - y1) < self.min_size:
                continue
            parsed.append({
                "text": text.strip(),
                "bbox": [x1, y1, x2, y2],
                "confidence": float(conf),
                "points": bbox_points,
            })
        return parsed

    def _extract_with_fallback(self, image: np.ndarray) -> List[dict]:
        """回退：检测文本区域但不识别具体文字"""
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy()

        # 自适应阈值
        local_mean = self._block_mean(gray, 15)
        binary = ((gray < local_mean * 0.85) & (gray < 200)).astype(np.uint8)

        # 水平膨胀连接字符
        h, w = binary.shape
        dilated = np.zeros_like(binary)
        for i in range(h):
            row = binary[i]
            in_text = False
            start = 0
            for j in range(w):
                if row[j] > 0 and not in_text:
                    in_text = True
                    start = j
                elif row[j] == 0 and in_text:
                    in_text = False
                    if j - start < 50:
                        dilated[i, start:j] = 1
                elif in_text:
                    pass
            if in_text and w - start < 50:
                dilated[i, start:] = 1

        # 连通域分析
        labels = self._connected_components(dilated)
        results = []
        for label_id in range(1, labels.max() + 1):
            ys, xs = np.where(labels == label_id)
            if len(ys) < 20:
                continue
            x1, y1 = xs.min(), ys.min()
            x2, y2 = xs.max(), ys.max()
            bw, bh = x2 - x1, y2 - y1
            if bw < 15 or bh < 4 or bh > 60:
                continue
            results.append({
                "text": "",
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": 0.3,
                "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            })
        return results

    @staticmethod
    def _block_mean(img: np.ndarray, block_size: int) -> np.ndarray:
        h, w = img.shape
        result = np.zeros_like(img)
        half = block_size // 2
        for i in range(h):
            for j in range(w):
                y1 = max(0, i - half)
                y2 = min(h, i + half + 1)
                x1 = max(0, j - half)
                x2 = min(w, j + half + 1)
                result[i, j] = img[y1:y2, x1:x2].mean()
        return result

    @staticmethod
    def _connected_components(binary: np.ndarray) -> np.ndarray:
        h, w = binary.shape
        labels = np.zeros((h, w), dtype=np.int32)
        next_label = 1
        eq = {}
        for y in range(h):
            for x in range(w):
                if binary[y, x] == 0: continue
                n = []
                if y > 0 and labels[y-1, x] > 0: n.append(labels[y-1, x])
                if x > 0 and labels[y, x-1] > 0: n.append(labels[y, x-1])
                if not n:
                    labels[y, x] = next_label
                    eq[next_label] = {next_label}
                    next_label += 1
                else:
                    m = min(n)
                    labels[y, x] = m
                    eq[m].add(m)
                    for e in n:
                        eq[m].add(e)
                        eq[e] = eq[m]
        old_to_new = {}
        nl = 1
        for k in sorted(eq.keys()):
            if k not in old_to_new:
                for e in eq[k]: old_to_new[e] = nl
                nl += 1
        for y in range(h):
            for x in range(w):
                if labels[y, x] > 0:
                    labels[y, x] = old_to_new.get(labels[y, x], 1)
        return labels

    def extract_text_from_region(self, image, region_bbox):
        x1, y1, x2, y2 = map(int, region_bbox)
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1: return None
        results = self.extract_text(image[y1:y2, x1:x2])
        if results:
            return " ".join(r["text"] for r in results if r["text"])
        return None
