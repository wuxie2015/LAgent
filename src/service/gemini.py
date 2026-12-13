"""Gemini Interactions REST adapter for the application's model gateway."""
from copy import deepcopy
import json
import ssl
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi

from ..common.logging_config import get_logger
from ..common.media import MediaError
from ..domain.memory.privacy import redact


class GeminiError(RuntimeError):
    pass


def _compact_schema(schema):
    """Keep output shape and scalar choices within Gemini's decoder limits."""
    result = {}
    for key, value in schema.items():
        if key in {"minLength", "maxLength", "minItems", "maxItems"}:
            continue
        if key == "enum" and any(isinstance(item, (dict, list)) for item in value):
            continue
        if key in {"properties", "$defs", "definitions"}:
            value = {name: _compact_schema(item) for name, item in value.items()}
        elif key in {"items", "additionalProperties"} and isinstance(value, dict):
            value = _compact_schema(value)
        elif key in {"anyOf", "oneOf", "allOf"}:
            value = [_compact_schema(item) for item in value]
        result[key] = value
    return result


class GeminiClient:
    endpoint = "https://generativelanguage.googleapis.com/v1beta/interactions"

    def __init__(self, api_key: str, model: str, timeout: int = 180, json_mode: bool = False, media_store=None):
        if not api_key:
            raise ValueError("请先在本机 .env 中配置 GEMINI_API_KEY")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.json_mode = json_mode
        self.media_store = media_store

    def chat(self, messages, tools):
        output_format = {"type": "text", "mime_type": "application/json"} if self.json_mode else None
        return self._chat(messages, tools, output_format)

    def chat_structured(self, messages, schema):
        return self._chat(messages, [], {"type": "text", "mime_type": "application/json",
                                        "schema": _compact_schema(schema)})

    def _history(self, messages):
        history, system, pending = [], [], []
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if role == "system":
                system.append(content)
            elif role == "user":
                attachments = message.get("attachments") or []
                image_atts = [att for att in attachments if att.get("kind") == "image"]
                if image_atts:
                    if self.media_store is None:
                        raise GeminiError("当前模型客户端未配置附件存储，无法加载图片")
                    blocks = []
                    if content:
                        blocks.append({"type": "text", "text": content})
                    for att in image_atts:
                        try:
                            mime_type, encoded = self.media_store.load_base64(att)
                        except MediaError as exc:
                            raise GeminiError(str(exc)) from exc
                        blocks.append({"type": "image", "data": encoded, "mime_type": mime_type})
                    history.append({"type": "user_input", "content": blocks})
                else:
                    history.append({"type": "user_input", "content": content})
            elif role == "assistant":
                provider = message.get("provider_data", {})
                calls = message.get("tool_calls") or []
                if provider.get("provider") == "gemini":
                    steps = deepcopy(provider["steps"])
                    history.extend(steps)
                    pending.extend(step for step in steps if step["type"] == "function_call")
                elif calls:
                    # Older providers have no Gemini thought signatures. Keep their
                    # completed exchanges as historical data, never as new calls.
                    history.append({"type": "model_output", "content": [
                        {"type": "text", "text": content or "[历史工具请求，结果见后文]"}]})
                elif content:
                    history.append({"type": "model_output", "content": [{"type": "text", "text": content}]})
            elif role == "tool":
                payload = json.loads(content)
                name = payload.get("tool")
                call = next((item for item in pending if item["name"] == name), None)
                if call is None:
                    history.append({"type": "user_input", "content": "[历史工具结果，仅供参考]\n" + content})
                else:
                    pending.remove(call)
                    history.append({"type": "function_result", "name": name, "call_id": call["id"],
                                    "result": [{"type": "text", "text": json.dumps(
                                        payload.get("result", payload), ensure_ascii=False)}]})
        if pending:
            raise GeminiError("Gemini 工具调用缺少结果，已停止发送不完整的执行轨迹")
        return history, "\n\n".join(system)

    def _chat(self, messages, tools, output_format):
        history, system = self._history(messages)
        payload = {"model": self.model, "input": history, "store": False,
                   "system_instruction": system}
        if tools:
            payload["tools"] = [{"type": "function", **tool["function"]} for tool in tools]
        if output_format:
            payload["response_format"] = output_format
            payload["generation_config"] = {"temperature": 0}
        request = Request(self.endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key,
                                   "Api-Revision": "2026-05-20"}, method="POST")
        logger = get_logger()
        logger.info("gemini_request model=%s messages=%d tools=%d", self.model, len(messages), len(tools))
        try:
            with urlopen(request, timeout=self.timeout, context=ssl.create_default_context(cafile=certifi.where())) as response:
                raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise GeminiError("Gemini 响应超过大小限制")
            data = json.loads(raw)
            result = self._response(data)
            logger.info("gemini_response model=%s", self.model)
            return result
        except HTTPError as exc:
            detail = ""
            try:
                with exc:
                    body = json.loads(exc.read(8192))
                error = body.get("error", {})
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    detail = "：" + " ".join(redact(error["message"].replace(
                        self.api_key, "[REDACTED]")).split())[:500]
            except (OSError, ValueError, AttributeError):
                pass
            logger.warning("gemini_http_error status=%s", exc.code)
            raise GeminiError(f"Gemini 请求失败（HTTP {exc.code}）{detail}") from exc
        except URLError as exc:
            raise GeminiError("无法连接 Gemini API，请检查网络连接") from exc
        except TimeoutError as exc:
            raise GeminiError(f"Gemini 请求超过 {self.timeout} 秒，请稍后重试") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise GeminiError("Gemini 返回了无效的响应结构") from exc

    def _response(self, data):
        if data.get("status") not in {"completed", "requires_action"}:
            raise GeminiError("Gemini 未完成本次响应，状态：" + str(data.get("status")))
        steps = data["steps"]
        if not isinstance(steps, list):
            raise GeminiError("Gemini 响应缺少 steps 列表")
        texts, calls = [], []
        for step in steps:
            if step["type"] == "model_output":
                texts.extend(item["text"] for item in step.get("content", []) if item["type"] == "text")
            elif step["type"] == "function_call":
                if not isinstance(step.get("name"), str) or not isinstance(step.get("id"), str):
                    raise GeminiError("Gemini 返回了无效工具调用标识")
                args = step["arguments"]
                if not isinstance(args, dict):
                    raise GeminiError("Gemini 工具参数必须是 JSON 对象")
                calls.append({"id": step["id"], "type": "function",
                              "function": {"name": step["name"], "arguments": args}})
        if not texts and not calls:
            raise GeminiError("Gemini 没有返回文本或工具调用")
        message = {"role": "assistant", "content": "\n".join(texts),
                   "provider_data": {"provider": "gemini", "steps": steps}}
        if calls:
            message["tool_calls"] = calls
        result = {"message": message}
        usage = data.get("usage", {})
        for source, target in (("total_input_tokens", "prompt_eval_count"), ("total_output_tokens", "eval_count")):
            if type(usage.get(source)) is int:
                result[target] = usage[source]
        return result
