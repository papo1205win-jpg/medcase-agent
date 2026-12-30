"""Hugging Face Spaces root entry point for the Track (9) Multi-Modal Diagnostic Workstation."""

from __future__ import annotations

import os

if os.getenv("SPACE_ID"):
    os.environ.setdefault("MEDCASE_CLOUD_DEMO", "1")
    os.environ.setdefault("SPECIALIST_DEVICE", "cpu")

from demo.app import build_demo

demo = build_demo()

if __name__ == "__main__":
    if os.getenv("SPACE_ID"):
        demo.launch()
    else:
        demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7860")))
