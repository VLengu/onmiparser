"""
OmniParser 主管线 — 集成检测 + OCR + 结构化的端到端流程
完全基于 Pillow + numpy，无需 cv2 / YOLO / EasyOCR
"""
from typing import Optional, Union
import numpy as np
from PIL import Image

from .config import OmniParserConfig
from .detection import UIDetector
from .detection.detector import EnhancedDetector
from .detection.yolo_detector import YOLODetector
from .ocr import OCREngine
from .structurer import Structurer
from .utils.visualizer import draw_combined_result, save_result


class OmniParser:
    """OmniParser 主类 — 屏幕解析管线的统一入口

    使用示例:
        parser = OmniParser()
        result = parser.parse("screenshot.png")
        print(result["text_output"])
    """

    def __init__(self, config: Optional[OmniParserConfig] = None):
        self.config = config or OmniParserConfig()
        self._initialized = False

    def _lazy_init(self):
        if self._initialized:
            return
        cfg = self.config

        if cfg.use_ui_specific_model:
            self.detector = YOLODetector(
                model_path=cfg.yolo_model_path,
                conf_threshold=cfg.yolo_confidence_threshold,
                iou_threshold=cfg.yolo_iou_threshold,
                device=cfg.yolo_device,
                imgsz=cfg.yolo_image_size,
            )
        else:
            self.detector = EnhancedDetector(UIDetector(
                conf_threshold=cfg.yolo_confidence_threshold,
                iou_threshold=cfg.yolo_iou_threshold,
                imgsz=cfg.yolo_image_size,
            ))

        self.ocr = OCREngine(
            languages=cfg.ocr_languages,
            min_size=cfg.ocr_min_size,
            confidence_threshold=cfg.ocr_confidence_threshold,
            paragraph=cfg.ocr_paragraph,
        )

        self.structurer = Structurer(
            merge_iou=cfg.merge_iou_threshold,
            sort_by=cfg.output_sort_by,
            assign_ids=cfg.assign_element_ids,
            max_elements=cfg.max_elements,
        )
        self._initialized = True

    def _load_image(self, source: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        if isinstance(source, str):
            pil = Image.open(source)
            return np.array(pil.convert("RGB"))
        elif isinstance(source, Image.Image):
            return np.array(source.convert("RGB"))
        elif isinstance(source, np.ndarray):
            if source.ndim == 2:
                return np.stack([source] * 3, axis=-1)
            if source.shape[2] == 4:
                return source[..., :3]
            return source.copy()
        raise TypeError(f"不支持的图像类型: {type(source)}")

    def parse(self, image_source: Union[str, np.ndarray, Image.Image]) -> dict:
        """解析屏幕截图，返回结构化结果

        Args:
            image_source: 图像路径、numpy 数组或 PIL Image

        Returns:
            dict: elements / text_output / element_count / image_size
        """
        self._lazy_init()
        image = self._load_image(image_source)
        h, w = image.shape[:2]

        # Step 1: UI 元素检测
        detections = self.detector.detect(image)

        # Step 2: OCR 文本提取
        ocr_results = self.ocr.extract_text(image)

        # Step 3: 合并与结构化
        elements = self.structurer.merge_results(detections, ocr_results)

        # Step 4: 格式化输出
        text_output = self.structurer.format_as_text(elements)
        json_output = self.structurer.format_for_llm(elements, (h, w))

        result = {
            "elements": elements,
            "text_output": text_output,
            "json_output": json_output,
            "element_count": len(elements),
            "image_size": (h, w),
        }
        return result

    def parse_and_draw(self, image_source: Union[str, np.ndarray, Image.Image],
                       save_path: Optional[str] = None) -> np.ndarray:
        """解析并绘制结果，返回可视化图像"""
        result = self.parse(image_source)
        image = self._load_image(image_source)
        viz = draw_combined_result(image, result["elements"], show_ids=True)
        if save_path:
            save_result(viz, save_path)
        return viz

    def parse_text(self, image_path: str) -> str:
        """快捷方法：仅返回文本描述"""
        result = self.parse(image_path)
        return result["text_output"]

