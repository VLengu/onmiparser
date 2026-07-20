
import numpy as np

class EnhancedDetector:
    def __init__(self, base_detector):
        self.base = base_detector

    def detect(self, image):
        h, w = image.shape[:2]
        detections = self.base.detect(image)
        text_regions = self._find_text_regions(image, h, w)
        for tr_box, _ in text_regions:
            overlaps = False
            for d in detections:
                if self._bbox_iou(tr_box, d["bbox"]) > 0.5:
                    overlaps = True
                    break
            if not overlaps:
                detections.append({"bbox": tr_box, "label": "text_region", "confidence": 0.4, "class_id": -1, "source": "text_hint"})
        return detections

    def _find_text_regions(self, image, h, w):
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy()
        gray = gray.astype(np.float32)
        thresh_val = gray.max() * 0.3
        text_mask = (gray < thresh_val).astype(np.uint8)
        h_dilated = self._dilate_h(text_mask, 5)
        labels = self._cc_label(h_dilated)
        regions = []
        for label_id in range(1, int(labels.max()) + 1):
            ys, xs = np.where(labels == label_id)
            if len(ys) < 30:
                continue
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()), int(ys.max())
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 5 or bh > h * 0.15:
                continue
            regions.append(([float(x1), float(y1), float(x2), float(y2)], len(ys)))
        return regions

    @staticmethod
    def _dilate_h(binary, width=5):
        h, w = binary.shape
        result = binary.copy()
        half = width // 2
        for i in range(h):
            ones = np.where(binary[i] == 1)[0]
            if len(ones) == 0:
                continue
            for pos in ones:
                result[i, max(0, pos-half):min(w, pos+half+1)] = 1
        return result

    @staticmethod
    def _cc_label(binary):
        h, w = binary.shape
        labels = np.zeros((h, w), dtype=np.int32)
        nl = 1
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
        for y in range(h):
            for x in range(w):
                if binary[y, x] == 0:
                    continue
                nbrs = []
                if y > 0 and labels[y-1, x] > 0:
                    nbrs.append(labels[y-1, x])
                if x > 0 and labels[y, x-1] > 0:
                    nbrs.append(labels[y, x-1])
                if not nbrs:
                    labels[y, x] = nl
                    parent[nl] = nl
                    nl += 1
                else:
                    m = min(nbrs)
                    labels[y, x] = m
                    for e in nbrs:
                        if e != m:
                            union(m, e)
        nids = {}
        nl2 = 1
        for y in range(h):
            for x in range(w):
                if labels[y, x] > 0:
                    r = find(labels[y, x])
                    if r not in nids:
                        nids[r] = nl2
                        nl2 += 1
                    labels[y, x] = nids[r]
        return labels

    @staticmethod
    def _bbox_iou(box1, box2):
        x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
        inter = max(0, x2-x1)*max(0, y2-y1)
        a1 = (box1[2]-box1[0])*(box1[3]-box1[1])
        a2 = (box2[2]-box2[0])*(box2[3]-box2[1])
        u = a1 + a2 - inter
        return inter/u if u > 0 else 0
