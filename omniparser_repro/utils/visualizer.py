"""
可视化工具 - 基于 Pillow 的实现，无需 opencv
"""
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT_COLOR = (255, 255, 255)
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
]


def _get_color(idx: int) -> Tuple[int, int, int]:
    return COLORS[idx % len(COLORS)]


def _np_to_pil(img: np.ndarray) -> Image.Image:
    if img.dtype != np.uint8:
        img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img.astype(np.uint8)
    if len(img.shape) == 2:
        return Image.fromarray(img, mode="L").convert("RGB")
    return Image.fromarray(img, mode="RGB")


def _pil_to_np(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img)


def _draw_label(draw: ImageDraw.Draw, x1: int, y1: int,
                label: str, color: Tuple[int, int, int]):
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.rectangle([x1, y1 - th - 4, x1 + tw + 4, y1], fill=color)
    draw.text((x1 + 2, y1 - th - 2), label, fill=TEXT_COLOR, font=font)


def draw_detections(
    image: np.ndarray, boxes: List[List[float]], labels: List[str],
    scores: Optional[List[float]] = None,
    show_labels: bool = True, show_scores: bool = True,
) -> np.ndarray:
    """绘制检测框"""
    pil = _np_to_pil(image.copy())
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except Exception:
        font = ImageFont.load_default()

    for i, (box, label) in enumerate(zip(boxes, labels)):
        color = _get_color(i)
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if show_labels:
            t = label
            if show_scores and scores is not None:
                t += f" {scores[i]:.2f}"
            _draw_label(draw, x1, y1, t, color)
    return _pil_to_np(pil)


def draw_ocr_results(
    image: np.ndarray, texts: List[str], boxes: List[List[float]],
    scores: Optional[List[float]] = None,
) -> np.ndarray:
    pil = _np_to_pil(image.copy())
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
    for i, (text, box) in enumerate(zip(texts, boxes)):
        color = (0, 200, 0)
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=1)
        t = text[:20]
        if scores is not None:
            t += f" ({scores[i]:.2f})"
        _draw_label(draw, x1, y1, t, color)
    return _pil_to_np(pil)


def draw_combined_result(image: np.ndarray, elements: list, show_ids: bool = True) -> np.ndarray:
    """绘制最终解析结果"""
    pil = _np_to_pil(image.copy())
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except Exception:
        font = ImageFont.load_default()

    for element in elements:
        elem_id = element.get("id", 0)
        box = element.get("bbox")
        text = element.get("text", "")
        elem_type = element.get("type", "unknown")
        if box is None:
            continue
        color = _get_color(elem_id)
        x1, y1, x2, y2 = map(int, box)

        # 半透明填充
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rectangle([x1, y1, x2, y2], fill=(*color, 40))
        pil = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(pil)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        if show_ids:
            t = f"[{elem_id}]"
            if text:
                t += f" {text[:30]}"
            if elem_type != "unknown":
                t += f" ({elem_type})"
            _draw_label(draw, x1, y1, t, color)

    return _pil_to_np(pil)


def save_result(image: np.ndarray, path: str):
    pil = _np_to_pil(image)
    pil.save(path)


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """保持兼容性的别名，实际返回 RGB ndarray"""
    return np.array(pil_image)

