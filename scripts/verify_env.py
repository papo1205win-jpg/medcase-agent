"""Verify local RTX 4070 Ti Super CUDA setup, Python dependencies, and Ollama VLM."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_imports() -> bool:
    modules = [
        "torch",
        "torchvision",
        "torchxrayvision",
        "open_clip",
        "transformers",
        "nibabel",
        "pydicom",
        "PIL",
        "openai",
        "langgraph",
        "pydantic",
        "gradio",
        "agent.state",
        "agent.llm_backend",
        "tools.ct_processor",
        "tools.specialists",
        "tools.registry",
        "eval.metrics",
    ]
    all_ok = True
    print(f"Python: {sys.version.split()[0]}")
    for mod in modules:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "ok")
            print(f"  [OK] {mod:<18} ({ver})")
        except Exception as exc:
            print(f"  [FAIL] {mod:<16} -> {exc}")
            all_ok = False
    return all_ok


def check_cuda() -> bool:
    import torch

    if not torch.cuda.is_available():
        print("  [FAIL] CUDA is NOT available in PyTorch!")
        return False
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    x = torch.randn((512, 512), device="cuda")
    y = (x @ x).mean().item()
    print(f"  [OK] CUDA GPU: {name} ({vram_gb:.1f} GB VRAM) | matmul test={y:.4f}")
    return True


def check_ollama(target_model: str = "qwen2.5vl:7b") -> bool:
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        print(f"  [OK] Ollama reachable. Installed models: {models}")
        if any(m.startswith(target_model) for m in models):
            print(f"  [OK] Target VLM '{target_model}' is ready!")
            from agent.llm_backend import LocalVLMClient

            client = LocalVLMClient(model=target_model)
            ping = client.chat(
                system_prompt="Reply with exactly one word: READY",
                user_text="Status check.",
                max_tokens=16,
            )
            print(f"  [OK] Live inference reply: '{ping.content.strip()}' ({ping.latency_ms:.0f} ms)")
            return True
        print(f"  [WARN] Target VLM '{target_model}' not found in Ollama list.")
        return False
    except Exception as exc:
        print(f"  [FAIL] Ollama not reachable at http://127.0.0.1:11434 -> {exc}")
        return False


def main() -> None:
    print("=== 1. Package Imports ===")
    ok_imports = check_imports()
    print("\n=== 2. PyTorch CUDA Check ===")
    ok_cuda = check_cuda() if ok_imports else False
    print("\n=== 3. Ollama VLM Check ===")
    ok_ollama = check_ollama()

    print("\n=== Summary ===")
    if ok_imports and ok_cuda and ok_ollama:
        print("ALL CHECKS PASSED! Environment is ready for MedCase-Agent.")
        sys.exit(0)
    print("Some checks failed or warned — see details above.")
    sys.exit(1)


if __name__ == "__main__":
    main()
