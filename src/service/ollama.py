from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..common.logging_config import get_logger
from ..domain.memory.privacy import redact


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, host: str, model: str, timeout: int = 180, json_mode: bool = False) -> None:
        self.host = host
        self.model = model
        self.timeout = timeout
        self.json_mode = json_mode

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return self._chat(messages, tools, "json" if self.json_mode else None)

    def chat_structured(self, messages: list[dict[str, Any]], schema: dict) -> dict[str, Any]:
        # Ollama cloud does not support schema-constrained decoding.
        output_format = "json" if self.model.endswith("-cloud") else schema
        return self._chat(messages, [], output_format, think=False)

    def _chat(self, messages, tools, output_format, think=None):
        logger = get_logger()
        logger.info("ollama_request model=%s messages=%d tools=%d", self.model, len(messages), len(tools))
        payload = json.dumps(
            {"model": self.model, "messages": messages, "tools": tools, "stream": False,
             **({"format": output_format, "options": {"temperature": 0}} if output_format else {}),
             **({"think": think} if think is not None else {})}
        ).encode("utf-8")
        request = Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
                logger.info("ollama_response model=%s", self.model)
                return result
        except HTTPError as exc:
            detail = ""
            try:
                with exc:
                    body = json.loads(exc.read(8192))
                if isinstance(body, dict) and isinstance(body.get("error"), str):
                    detail = "：" + " ".join(redact(body["error"]).split())[:500]
            except (OSError, ValueError):
                pass
            logger.warning("ollama_http_error host=%s status=%s", self.host, exc.code)
            raise OllamaError(
                f"Ollama 请求失败（HTTP {exc.code}，{self.host}/api/chat）{detail}"
            ) from exc
        except URLError as exc:
            logger.exception("ollama_connection_failed host=%s", self.host)
            raise OllamaError(
                f"无法连接 Ollama（{self.host}）。请确认它已启动：ollama serve"
            ) from exc
        except json.JSONDecodeError as exc:
            logger.exception("ollama_invalid_response")
            raise OllamaError("Ollama 返回了无法解析的响应。") from exc
