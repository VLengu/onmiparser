"""
LLM Agent demo - control screen with natural language

Usage:
    python demo_agent.py "open WeChat"
    python demo_agent.py "search for a group"
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omniparser_repro import OmniParser, OmniParserConfig
from omniparser_repro.agent import LLMAgent


def main():
    instruction = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Enter instruction: ")
    if not instruction:
        instruction = "Describe the current screen"

    cfg = OmniParserConfig(use_ui_specific_model=True)
    if not cfg.llm_api_key:
        cfg.llm_api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    parser = OmniParser(config=cfg)

    agent = LLMAgent(
        omniparser=parser,
        api_key=cfg.llm_api_key or None,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
    )

    try:
        agent.run(instruction)
    except ValueError as e:
        print(f"\nError: {e}")
        print("Set your DeepSeek API Key:")
        print("  1. Edit config.py and set llm_api_key")
        print("  2. Or set env var: set DEEPSEEK_API_KEY=sk-xxx")


if __name__ == "__main__":
    main()