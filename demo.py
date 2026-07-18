#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OmniParser Reproduction - 演示&测试脚本
用法:
  python demo.py                  # 生成 UI 假图并测试
  python demo.py screenshot.png   # 解析真实截图
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from omniparser_repro import OmniParser
from omniparser_repro.utils.visualizer import save_result


def create_test_image(path="tests/samples/test_ui.png"):
    """生成带 UI 元素的测试截图"""
    img = Image.new("RGB", (800, 600), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
    # 顶部标题栏
    draw.rectangle([0, 0, 800, 40], fill=(50, 50, 50))
    draw.text((20, 10), "My Application - Dashboard", fill=(255, 255, 255), font=font)
    # 侧边栏
    draw.rectangle([0, 40, 150, 600], fill=(220, 220, 220), outline=(200, 200, 200))
    for i, t in enumerate(["Home", "Settings", "Profile", "Logout"]):
        draw.rectangle([10, 60+i*40, 140, 90+i*40], fill=(200,200,200), outline=(180,180,180))
        draw.text((20, 67+i*40), t, fill=(0,0,0), font=font)
    # 按钮
    draw.rectangle([200, 100, 350, 150], fill=(0, 120, 210), outline=(0, 100, 190))
    draw.text((230, 120), "Submit", fill=(255, 255, 255), font=font)
    draw.rectangle([380, 100, 500, 150], fill=(200,200,200), outline=(180,180,180))
    draw.text((410, 120), "Cancel", fill=(0,0,0), font=font)
    # 输入框
    draw.rectangle([200, 200, 550, 240], fill=(255,255,255), outline=(180,180,180))
    draw.text((210, 212), "Enter your name...", fill=(150,150,150), font=font)
    # 列表
    for i in range(4):
        y = 280 + i * 30
        draw.rectangle([200, y, 750, y+28], fill=(255,255,255) if i%2==0 else (245,245,245), outline=(200,200,200))
        draw.text((210, y+6), "Item %d" % (i+1), fill=(0,0,0), font=font)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    print("Test image saved:", path)
    return np.array(img)


def main():
    parser = OmniParser()
    print("OmniParser Reproduction v0.1.0")
    print("=" * 50)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        img_path = sys.argv[1]
        img_np = np.array(Image.open(img_path).convert("RGB"))
    else:
        img_path = "tests/samples/test_ui.png"
        img_np = create_test_image(img_path)
    print("Input shape:", img_np.shape)
    print("Parsing...")
    result = parser.parse(img_np)
    print("Found %d elements" % result["element_count"])
    print("--- Screen Description ---")
    print(result["text_output"])
    print("---")
    viz = parser.parse_and_draw(img_np, "outputs/result_viz.png")
    print("Visualization saved to outputs/result_viz.png")


if __name__ == "__main__":
    main()
