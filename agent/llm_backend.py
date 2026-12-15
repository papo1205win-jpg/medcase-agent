"""Unified VLM/LLM client supporting Ollama native /api/chat (with 16k num_ctx) and OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()


@dataclass
class VLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def parse_json_lenient(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from VLM/LLM output (handles markdown fences or chatter)."""
    text = (raw or "").strip()
    if not text:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _encode_image_raw_b64(image_or_path: str | Path | Image.Image, max_side: int = 768) -> str:
    """Load/resize an image and return raw base64-encoded JPEG string."""
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path)
    else:
        img = image_or_path
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def encode_image_base64(image_or_path: str | Path | Image.Image, max_side: int = 768) -> str:
    """Return a JPEG data URL for OpenAI-compatible endpoints."""
    return f"data:image/jpeg;base64,{_encode_image_raw_b64(image_or_path, max_side=max_side)}"


class LocalVLMClient:
    """Multimodal client defaulting to local Ollama with 16k context window."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        num_ctx: int | None = None,
    ) -> None:
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY", "ollama")
        self.model = model or os.getenv("VLM_MODEL", "qwen2.5vl:7b")
        self.num_ctx = num_ctx or int(os.getenv("OLLAMA_NUM_CTX", "16384"))
        self._is_ollama = "11434" in self.base_url or self.api_key == "ollama"
        self._ollama_root = self.base_url.rstrip("/")
        if self._ollama_root.endswith("/v1"):
            self._ollama_root = self._ollama_root[:-3]
        self._http = httpx.Client(timeout=300.0)
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str | Path | Image.Image] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> VLMResponse:
        imgs = images or []
        max_side = 512 if len(imgs) >= 4 else 768

        if self._is_ollama:
            user_msg: dict[str, Any] = {"role": "user", "content": user_text}
            if imgs:
                user_msg["images"] = [_encode_image_raw_b64(img, max_side=max_side) for img in imgs]

            payload: dict[str, Any] = {
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    user_msg,
                ],
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "num_ctx": self.num_ctx,
                },
            }
            if json_mode:
                payload["format"] = "json"

            t0 = time.perf_counter()
            resp = self._http.post(f"{self._ollama_root}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            return VLMResponse(
                content=(data.get("message") or {}).get("content", "") or "",
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                latency_ms=latency_ms,
            )

        # OpenAI-compatible remote endpoint path
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for img in imgs:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_base64(img, max_side=max_side)},
                }
            )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return VLMResponse(
            content=text,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency_ms,
        )
