"""注意力量系统 - 将用户描述的位置映射到屏幕坐标区域"""


# 位置关键词 -> 归一化坐标 (x1, y1, x2, y2)，范围 0.0~1.0
LOCATIONS = {
    # 四角
    "左上角": (0.0, 0.0, 0.45, 0.45),
    "左上":   (0.0, 0.0, 0.45, 0.45),
    "右上角": (0.55, 0.0, 1.0, 0.45),
    "右上":   (0.55, 0.0, 1.0, 0.45),
    "左下角": (0.0, 0.55, 0.45, 1.0),
    "左下":   (0.0, 0.55, 0.45, 1.0),
    "右下角": (0.55, 0.55, 1.0, 1.0),
    "右下":   (0.55, 0.55, 1.0, 1.0),
    # 边
    "顶部": (0.0, 0.0, 1.0, 0.3),
    "顶端": (0.0, 0.0, 1.0, 0.3),
    "底部": (0.0, 0.7, 1.0, 1.0),
    "底端": (0.0, 0.7, 1.0, 1.0),
    "左边": (0.0, 0.0, 0.35, 1.0),
    "左侧": (0.0, 0.0, 0.35, 1.0),
    "右边": (0.65, 0.0, 1.0, 1.0),
    "右侧": (0.65, 0.0, 1.0, 1.0),
    # 中间区域
    "中间": (0.2, 0.2, 0.8, 0.8),
    "中央": (0.25, 0.25, 0.75, 0.75),
    "正中央": (0.35, 0.35, 0.65, 0.65),
    # 最边
    "最左边": (0.0, 0.0, 0.12, 1.0),
    "最左":   (0.0, 0.0, 0.12, 1.0),
    "最右边": (0.88, 0.0, 1.0, 1.0),
    "最右":   (0.88, 0.0, 1.0, 1.0),
    "最上面": (0.0, 0.0, 1.0, 0.12),
    "最上边": (0.0, 0.0, 1.0, 0.12),
    "最上":   (0.0, 0.0, 1.0, 0.12),
    "最下面": (0.0, 0.88, 1.0, 1.0),
    "最下边": (0.0, 0.88, 1.0, 1.0),
    "最下":   (0.0, 0.88, 1.0, 1.0),
    # 中间区域（偏）
    "中间偏左": (0.05, 0.15, 0.5, 0.85),
    "中间偏右": (0.5, 0.15, 0.95, 0.85),
    "中间偏上": (0.15, 0.05, 0.85, 0.5),
    "中间偏下": (0.15, 0.5, 0.85, 0.95),

}


def parse_location(instruction: str):
    """从指令中解析位置关键词。
    返回 (region, cleaned_instruction) 或 (None, instruction)
    """
    sorted_items = sorted(LOCATIONS.items(), key=lambda x: len(x[0]), reverse=True)
    for keyword, region in sorted_items:
        if keyword in instruction:
            cleaned = instruction.replace(keyword, "").strip()
            return region, cleaned
    return None, instruction


def crop_image(img, region):
    h, w = img.shape[:2]
    x1 = int(region[0] * w)
    y1 = int(region[1] * h)
    x2 = int(region[2] * w)
    y2 = int(region[3] * h)
    return img[y1:y2, x1:x2], (x1, y1)


def offset_elements(elements, offset_x, offset_y):
    for elem in elements:
        elem["bbox"][0] += offset_x
        elem["bbox"][1] += offset_y
        elem["bbox"][2] += offset_x
        elem["bbox"][3] += offset_y
    return elements