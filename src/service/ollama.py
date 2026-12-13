from __future__ import annotations

import json
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi

from ..common.logging_config import get_logger
from ..common.media import MediaError
from ..domain.memory.privacy import redact


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        timeout: int = 600,
        json_mode: bool = False,
        api_key: str = "",
        verify_ssl: bool = True,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        media_store=None,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.json_mode = json_mode
        self.api_key = api_key.strip()
        self.verify_ssl = verify_ssl
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.think = think
        self.media_store = media_store

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return self._chat(messages, tools, "json" if self.json_mode else None, think=self.think)

    def chat_structured(self, messages: list[dict[str, Any]], schema: dict) -> dict[str, Any]:
        # Ollama cloud does not support schema-constrained decoding.
        output_format = "json" if self.model.endswith("-cloud") else schema
        return self._chat(messages, [], output_format, think=False)

    def _ssl_context(self) -> ssl.SSLContext | None:
        if not self.host.lower().startswith("https://"):
            return None
        if self.verify_ssl:
            return ssl.create_default_context(cafile=certifi.where())
        return ssl._create_unverified_context()

    def _encode_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        wire: list[dict[str, Any]] = []
        image_count = 0
        for message in messages:
            attachments = message.get("attachments") or []
            clean = {k: v for k, v in message.items() if k != "attachments"}
            images = list(clean.get("images") or [])
            for att in attachments:
                if att.get("kind") != "image":
                    continue
                if self.media_store is None:
                    raise OllamaError("当前模型客户端未配置附件存储，无法加载图片")
                try:
                    _, encoded = self.media_store.load_base64(att)
                except MediaError as exc:
                    raise OllamaError(str(exc)) from exc
                images.append(encoded)
                image_count += 1
            if images:
                clean["images"] = images
            wire.append(clean)
        return wire, image_count

    def _chat(self, messages, tools, output_format, think=None):
        logger = get_logger()
        wire_messages, image_count = self._encode_messages(messages)
        logger.info(
            "ollama_request model=%s messages=%d tools=%d images=%d",
            self.model, len(wire_messages), len(tools), image_count,
        )
        options: dict[str, Any] = {}
        if output_format:
            options["temperature"] = 0
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict
        body: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "tools": tools,
            "stream": False,
        }
        if output_format:
            body["format"] = output_format
        if options:
            body["options"] = options
        if think is not None:
            body["think"] = think
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.host}/api/chat",
            data=payload,
            headers=headers,
            method="POST",
        )
        open_kwargs: dict[str, Any] = {"timeout": self.timeout}
        context = self._ssl_context()
        if context is not None:
            open_kwargs["context"] = context
        try:
            with urlopen(request, **open_kwargs) as response:
                result = json.loads(response.read().decode("utf-8"))
                logger.info("ollama_response model=%s", self.model)
                return result
        except HTTPError as exc:
            detail = ""
            try:
                with exc:
                    body = json.loads(exc.read(8192))
                if isinstance(body, dict) and isinstance(body.get("error"), str):
                    raw_error = body["error"]
                    if self.api_key:
                        raw_error = raw_error.replace(self.api_key, "[REDACTED]")
                    detail = "：" + " ".join(redact(raw_error).split())[:500]
            except (OSError, ValueError):
                pass
            logger.warning("ollama_http_error host=%s status=%s", self.host, exc.code)
            raise OllamaError(
                f"Ollama 请求失败（HTTP {exc.code}，{self.host}/api/chat）{detail}"
            ) from exc
        except URLError as exc:
            logger.exception("ollama_connection_failed host=%s", self.host)
            raise OllamaError(
                f"无法连接 Ollama（{self.host}）。请确认服务已启动或代理地址、证书配置正确"
            ) from exc
        except TimeoutError as exc:
            logger.warning("ollama_timeout host=%s timeout=%s", self.host, self.timeout)
            raise OllamaError(f"Ollama 请求超过 {self.timeout} 秒，请稍后重试") from exc
        except json.JSONDecodeError as exc:
            logger.exception("ollama_invalid_response")
            raise OllamaError("Ollama 返回了无法解析的响应。") from exc
