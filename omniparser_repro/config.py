"""
OmniParser 配置模块
集中管理所有可调参数：检测阈值、OCR 参数、输出格式等。
"""
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class OmniParserConfig:
    # YOLO Detector
    yolo_model_path: str = "icon_detect/model.pt"
    yolo_confidence_threshold: float = 0.25
    yolo_iou_threshold: float = 0.7
    yolo_device: str = "cpu"
    yolo_image_size: int = 1280
    # UI-specific detector
    use_ui_specific_model: bool = False
    ui_model_path: Optional[str] = None
    # OCR (EasyOCR)
    ocr_languages: list = field(default_factory=lambda: ["ch_sim", "en"])
    ocr_paragraph: bool = False
    ocr_min_size: int = 10
    ocr_confidence_threshold: float = 0.3
    # Structurer
    merge_iou_threshold: float = 0.5
    output_sort_by: str = "top_left"
    assign_element_ids: bool = True
    # Agent
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    # Agent
    include_screenshot_base64: bool = False
    max_elements: int = 200
    # Visualization
    viz_show_labels: bool = True
    viz_show_scores: bool = True
