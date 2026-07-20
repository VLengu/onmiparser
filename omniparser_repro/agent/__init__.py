"""
Agent 集成层 - 将 OmniParser 接入 LLM Agent 使用
让 LLM 能通过 OmniParser 看懂屏幕
"""
from typing import Optional
import numpy as np
from .llm_agent import LLMAgent


class ScreenAgent:
    """屏幕 Agent - 提供 LLM 友好的屏幕解析接口"""

    def __init__(self, omniparser=None, screenshot_func=None):
        from omniparser_repro import OmniParser
        self.parser = omniparser or OmniParser()
        self.screenshot_func = screenshot_func or self._default_screenshot

    def _default_screenshot(self):
        import pyautogui
        return np.array(pyautogui.screenshot())

    def observe(self, screenshot=None):
        if screenshot is None:
            screenshot = self.screenshot_func()
        return self.parser.parse(screenshot)

    def get_screen_text(self, screenshot=None):
        return self.observe(screenshot)["text_output"]

    def get_element_by_id(self, element_id, screenshot=None):
        for e in self.observe(screenshot)["elements"]:
            if e.get("id") == element_id:
                return e
        return None

    def find_element(self, text, screenshot=None):
        t = text.lower()
        for e in self.observe(screenshot)["elements"]:
            if t in e.get("text", "").lower():
                return e
        return None

    def get_interactive_elements(self, screenshot=None):
        types = {"button", "input", "link", "dropdown", "checkbox", "tab", "icon"}
        return [e for e in self.observe(screenshot)["elements"] if e.get("type") in types]

__all__ = ["ScreenAgent", "LLMAgent"]
