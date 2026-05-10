from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import requests


class OllamaClient:
    def __init__(self, base_url: str | None = None, timeout: float = 180.0) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return response.ok
        except requests.RequestException:
            return False

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        image_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
        if image_paths:
            payload["images"] = [
                base64.b64encode(Path(path).read_bytes()).decode("ascii")
                for path in image_paths
            ]
        response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
        response.raise_for_status()
        raw = response.json().get("response", "{}")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw_response": raw}
