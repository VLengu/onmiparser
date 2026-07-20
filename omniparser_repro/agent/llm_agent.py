from typing import Optional
import numpy as np
# ScreenAgent imported lazily


class LLMAgent:
    """LLM Agent - observe screen, think with LLM, execute actions."""

    def __init__(self, omniparser=None, api_key=None, base_url=None, model=None, screenshot_func=None):
        from . import ScreenAgent
        self.screen_agent = ScreenAgent(omniparser=omniparser, screenshot_func=screenshot_func)
        self.api_key = api_key or ""
        self.base_url = base_url or "https://api.deepseek.com"
        self.model = model or "deepseek-chat"
        self._client = None

    def _init_client(self):
        if self._client is not None:
            return
        if not self.api_key:
            raise ValueError(
                "LLM API key not set. Set llm_api_key in config, "
                "or pass api_key= to LLMAgent()."
            )
        from openai import OpenAI
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def observe(self) -> dict:
        """Take a screenshot and parse it with OmniParser."""
        return self.screen_agent.observe()

    def describe_screen(self, result: dict) -> str:
        """Format parsed screen for LLM consumption."""
        lines = [f"\u5c4f\u5e55\u4e0a\u6709 {result['element_count']} \u4e2aUI\u5143\u7d20\uff1a"]
        for elem in result["elements"]:
            eid = elem["id"]
            etype = elem.get("type", "unknown")
            bbox = elem["bbox"]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            text = elem.get("text", "")
            if text:
                lines.append(f"  [{eid}] type={etype} center=({cx},{cy}) text=\"{text}\"")
            else:
                lines.append(f"  [{eid}] type={etype} center=({cx},{cy})")
        return "\n".join(lines)

    def think(self, screen_desc: str, instruction: str) -> str:
        """Send screen description + instruction to LLM, get action plan."""
        self._init_client()

        system_prompt = (
            "You are a screen operation assistant. You receive a list of UI elements on the screen.\n"
            "Based on user instructions, return action steps.\n\n"
            "Each element has ID, type, center coordinates, and text content.\n"
            "Return one action per line in exactly this format:\n"
            "- click(ID)           -- click element with that ID\n"
            "- type(ID, \"text\")   -- type text into input field ID\n"
            "- scroll(direction)    -- scroll up or down\n"
            "- done                -- task completed\n\n"
            "Example:\n"
            "click(12)\n"
            "type(5, \"hello\")\n"
            "scroll(down)\n"
            "done"
        )

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Current screen:\n{screen_desc}\n\nUser instruction: {instruction}"},
            ],
            temperature=0.1,
        )
        return resp.choices[0].message.content

    def act(self, actions: str, result: dict):
        """Execute action commands from LLM response via pyautogui."""
        import pyautogui
        pyautogui.PAUSE = 0.5

        for line in actions.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            if line.startswith("click("):
                try:
                    eid = int(line[6:line.index(")")])
                    for elem in result["elements"]:
                        if elem["id"] == eid:
                            bbox = elem["bbox"]
                            cx = (bbox[0] + bbox[2]) / 2
                            cy = (bbox[1] + bbox[3]) / 2
                            pyautogui.click(int(cx), int(cy))
                            print(f"  [act] click [{eid}] at ({int(cx)},{int(cy)})")
                            break
                except (ValueError, IndexError):
                    print(f"  [act] bad click command: {line}")

            elif line.startswith("type("):
                import re
                m = re.match(r'type\((\d+),\s*"([^"]*)"\s*\)', line)
                if m:
                    eid = int(m.group(1))
                    text = m.group(2)
                    for elem in result["elements"]:
                        if elem["id"] == eid:
                            bbox = elem["bbox"]
                            cx = (bbox[0] + bbox[2]) / 2
                            cy = (bbox[1] + bbox[3]) / 2
                            pyautogui.click(int(cx), int(cy))
                            pyautogui.write(text, interval=0.05)
                            print(f"  [act] type [{eid}] \"{text}\" at ({int(cx)},{int(cy)})")
                            break
                else:
                    print(f"  [act] bad type command: {line}")

            elif line.startswith("scroll("):
                try:
                    direction = line[7:line.index(")")]
                    if "down" in direction.lower():
                        pyautogui.scroll(-5)
                        print("  [act] scroll down")
                    else:
                        pyautogui.scroll(5)
                        print("  [act] scroll up")
                except ValueError:
                    print(f"  [act] bad scroll command: {line}")

    def run(self, instruction: str, max_steps: int = 10):
        """Observe -> Think -> Act loop."""
        print("\n=== LLM Agent started ===")
        print(f"Instruction: {instruction}\n")

        for step in range(1, max_steps + 1):
            print(f"\n--- Step {step} ---")

            result = self.observe()
            screen_desc = self.describe_screen(result)
            print(f"Screen parsed: {result['element_count']} elements")

            actions = self.think(screen_desc, instruction)
            print(f"LLM actions:\n{actions}\n")

            if "done" in actions.strip().lower():
                print("Task completed!")
                return

            self.act(actions, result)

        print(f"Reached max steps ({max_steps}), task may be incomplete")