# OmniParser Reproduction

从零复现 **Microsoft OmniParser** — 屏幕 GUI 解析器。
让 LLM 能看懂屏幕上的 UI 元素。

## 架构

```
截图 → UI检测(纯numpy) + OCR(可选EasyOCR) → 结构化合并 → LLM友好输出
```

| 模块 | 功能 | 技术选型 |
|------|------|----------|
| `detection/` | UI 元素检测 | 纯 numpy 边缘检测 + 连通域分析
| `ocr/` | 文本识别 | EasyOCR（可选，回退到文本区域检测）
| `structurer/` | 合并检测+OCR为结构化输出 | 启发式规则 + 空间排序
| `agent/` | LLM Agent 集成层 | ScreenAgent API
| `utils/` | 可视化工具 | Pillow ImageDraw

## 快速开始

```bash
pip install -r requirements.txt   # 安装（可选：核心依赖已内置）
python demo.py                     # 运行演示
```

零依赖运行（不需要 opencv / torch / ultralytics）：
```python
from omniparser_repro import OmniParser
import numpy as np
from PIL import Image
parser = OmniParser()
img = np.array(Image.open("screenshot.png").convert("RGB"))
result = parser.parse(img)
for elem in result["elements"]:
    print("[%d] type=%s bbox=%s text=%s" % (
        elem["id"], elem["type"], elem["bbox"], elem["text"]))
```

## 7天计划（当前进度）

| 天 | 内容 | 状态 |
|----|------|------|
| Day 1 | 环境搭建 + 项目结构 + README | ✅
| Day 2-3 | UI元素检测模块 | ✅（纯numpy实现）
| Day 4 | OCR 模块 | ✅（回退模式可用）
| Day 5 | 结构化输出模块 | ✅
| Day 6 | 集成测试 + 调优 | 🔄 已完成基础测试
| Day 7 | Agent集成 + 文档 | ✅（代码已写）

## 输出格式

每个 UI 元素包含：
- `id`：唯一编号
- `type`：元素类型（button / text / input / icon / link / panel...）
- `bbox`：边界框 [x1, y1, x2, y2]
- `text`：识别到的文本
- `confidence`：置信度
- `source`：来源（edge_detection / ocr / merged）

## 待办 / 可扩展方向

- [ ] 安装 YOLOv8 + 微调 UI 检测权重
- [ ] 安装 EasyOCR 获取真实文本识别能力
- [ ] 对接 GPT-4o / Claude 等 LLM 实现自动操作
- [ ] 用真实截图（微信、VSCode、浏览器）验证检测效果
- [ ] 优化检测速度（当前 ~8s/800x600，可降至 <1s）
