"""
结构化输出模块 —— 将检测结果 + OCR 结果合并为 OmniParser 兼容格式
"""
from typing import List, Optional
import numpy as np

class Structurer:
    """将检测和 OCR 结果转化为结构化表示"""

    def __init__(self, merge_iou: float = 0.5,
                 sort_by: str = "top_left",
                 assign_ids: bool = True,
                 max_elements: int = 200):
        self.merge_iou = merge_iou
        self.sort_by = sort_by
        self.assign_ids = assign_ids
        self.max_elements = max_elements

    def merge_results(self, detections: List[dict],
                      ocr_results: List[dict]) -> List[dict]:
        """合并检测结果和 OCR 结果到统一元素列表

        策略:
        1. 对每个检测框，查找与之重叠的 OCR 文本
        2. 根据检测框类型 + 文本内容推断 UI 元素类型
        3. 将未重叠的 OCR 文本作为独立文本元素加入

        Args:
            detections: YOLO 检测结果
            ocr_results: OCR 提取结果

        Returns:
            list[dict]: 每个元素:
                - bbox: [x1, y1, x2, y2]
                - text: str (合成文本)
                - type: str (元素类型)
                - confidence: float
                - source: str ("detector" | "ocr" | "merged")
        """
        elements = []
        used_ocr = [False] * len(ocr_results)

        for det in detections:
            db = det["bbox"]
            matched_texts = []
            max_conf = det.get("confidence", 0.0)

            for i, ocr in enumerate(ocr_results):
                ob = ocr["bbox"]
                iou = self._iou(db, ob)
                if iou > self.merge_iou or self._contains(db, ob):
                    matched_texts.append(ocr["text"])
                    used_ocr[i] = True
                    max_conf = max(max_conf, ocr.get("confidence", 0.0))

            text = " | ".join(matched_texts) if matched_texts else ""
            elem_type = self._infer_type(det, text)
            elements.append({
                "bbox": db,
                "text": text,
                "type": elem_type,
                "confidence": max_conf,
                "source": "merged" if matched_texts else "detector",
            })

        # 未匹配的 OCR 文本作为独立元素
        for i, ocr in enumerate(ocr_results):
            if not used_ocr[i]:
                elements.append({
                    "bbox": ocr["bbox"],
                    "text": ocr["text"],
                    "type": "text",
                    "confidence": ocr.get("confidence", 0.0),
                    "source": "ocr",
                })

        # 排序 & 去重
        elements = self._deduplicate(elements)
        elements = self._sort_elements(elements)

        # 裁剪到最大数量
        elements = elements[:self.max_elements]

        # 分配 ID
        if self.assign_ids:
            for idx, elem in enumerate(elements):
                elem["id"] = idx + 1

        return elements

    def _iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0

    def _contains(self, outer, inner):
        """检查 outer 框是否包含 inner 框"""
        return (outer[0] <= inner[0] and outer[1] <= inner[1]
                and outer[2] >= inner[2] and outer[3] >= inner[3])

    def _infer_type(self, detection: dict, text: str) -> str:
        """根据检测结果和文本推断 UI 元素类型"""
        label = detection.get("label", "").lower()
        text_lower = text.lower()

        # 基于 COCO 标签映射
        type_map = {
            "person": "icon",
            "cell phone": "device",
            "laptop": "device",
            "tv": "screen",
            "book": "content",
            "clock": "widget",
        }
        if label in type_map:
            return type_map[label]

        # 基于文本内容启发式判断
        if not text:
            return "icon" if label != "region" else "unknown"
        if text_lower.startswith("http") or "." in text_lower[:10]:
            return "link"
        keywords = {
            "button": ["button", "click", "submit", "ok", "cancel",
                       "save", "delete", "add", "create", "search"],
            "input": ["input", "search", "enter", "type", "find"],
            "checkbox": ["checkbox", "check", "select all"],
            "dropdown": ["dropdown", "select", "choose"],
            "tab": ["tab", "tab ", " tab"],
            "heading": ["heading", "title", "header"],
        }
        for elem_type, kw_list in keywords.items():
            if any(kw in text_lower for kw in kw_list):
                return elem_type
        return "text"

    def _sort_elements(self, elements: List[dict]) -> List[dict]:
        if self.sort_by == "top_left":
            elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
        elif self.sort_by == "left_to_right":
            elements.sort(key=lambda e: (e["bbox"][0], e["bbox"][1]))
        elif self.sort_by == "top_to_bottom":
            elements.sort(key=lambda e: e["bbox"][1])
        return elements

    def _deduplicate(self, elements: List[dict]) -> List[dict]:
        """去除高度重叠的元素"""
        if not elements:
            return []
        keep = []
        for elem in elements:
            duplicate = False
            for kept in keep:
                iou = self._iou(elem["bbox"], kept["bbox"])
                if iou > 0.85:
                    duplicate = True
                    break
            if not duplicate:
                keep.append(elem)
        return keep

    def format_for_llm(self, elements: List[dict], image_size: tuple = None) -> dict:
        """将元素列表格式化为 LLM 友好的结构化输出"""
        output = {
            "screen_width": image_size[1] if image_size else None,
            "screen_height": image_size[0] if image_size else None,
            "element_count": len(elements),
            "elements": elements,
        }
        return output

    def format_as_text(self, elements: List[dict]) -> str:
        """格式化为纯文本描述，类似 OmniParser 的文本输出"""
        lines = []
        for elem in elements:
            elem_id = elem.get("id", "?")
            x1, y1, x2, y2 = map(int, elem["bbox"])
            text = elem.get("text", "")
            elem_type = elem.get("type", "unknown")
            if text:
                lines.append(f"[{elem_id}] type={elem_type} bbox=[{x1},{y1},{x2},{y2}] text=\"{text}\"")
            else:
                lines.append(f"[{elem_id}] type={elem_type} bbox=[{x1},{y1},{x2},{y2}]")
        return "\n".join(lines)
