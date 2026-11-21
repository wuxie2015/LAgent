import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from src.application.agent import Agent
from src.application.cli import _model_client, main
from src.application.memory_manager import MemoryManager
from src.common.config import Settings
from src.service.gemini import GeminiClient, GeminiError, _compact_schema
from src.service.memory_store import JsonMemoryStore
from src.tools.read_only import ProjectFilesTool
from src.tools.write_file import WriteFileTool


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(json.dumps(data).encode())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def output(text):
    return {"status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "text", "text": text}]}]}


class GeminiTests(unittest.TestCase):
    def test_agent_executes_tool_and_replays_exact_signed_steps(self):
        first = {"status": "requires_action", "steps": [
            {"type": "thought", "signature": "opaque-signature"},
            {"type": "function_call", "id": "gemini-call-1", "name": "write_file",
             "arguments": {"path": "hello.py", "content": "print('hello')\n"}},
        ]}
        last = output("已创建 hello.py。")
        last["usage"] = {"total_input_tokens": 100, "total_output_tokens": 10}
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory) / "memory") as store:
            memory = MemoryManager("system", store)
            tool = WriteFileTool(ProjectFilesTool(Path(directory)))
            client = GeminiClient("fake-key", "gemini-3.5-flash-lite")
            with patch("src.service.gemini.urlopen", side_effect=[Response(first), Response(last)]) as request:
                agent = Agent(client, [tool], "system", memory=memory)
                self.assertEqual(agent.ask("创建 hello.py"), "已创建 hello.py。")
            self.assertEqual((Path(directory) / "hello.py").read_text(), "print('hello')\n")
            requests = [json.loads(call.args[0].data) for call in request.call_args_list]
            self.assertFalse(requests[0]["store"])
            self.assertIn("system", requests[0]["system_instruction"])
            self.assertEqual(requests[0]["tools"][0]["name"], "write_file")
            self.assertEqual(request.call_args.args[0].get_header("X-goog-api-key"), "fake-key")
            history = requests[1]["input"]
            position = history.index(first["steps"][0])
            self.assertEqual(history[position:position + 2], first["steps"])
            result = next(step for step in history if step["type"] == "function_result")
            self.assertEqual(result["call_id"], "gemini-call-1")
            self.assertEqual(json.loads(result["result"][0]["text"])["status"], "created")
            self.assertEqual(agent.last_run_metrics["calls"][-1]["eval_count"], 10)
            restored = MemoryManager("system", store)
            persisted = restored.state.recent_turns[-1]["messages"]
            self.assertEqual(persisted[1]["provider_data"]["steps"], first["steps"])
            for fragment in restored._fragments(restored.state.recent_turns[-1]):
                self.assertTrue(all("provider_data" not in message for message in fragment["messages"]))

    def test_structured_memory_and_json_mode_use_response_format(self):
        client = GeminiClient("fake-key", "gemini-3.5-flash-lite", json_mode=True)
        schema = {"type": "object", "properties": {"facts": {"type": "array"}}}
        with patch("src.service.gemini.urlopen", side_effect=lambda *a, **k: Response(output("{}"))) as request:
            client.chat_structured([{"role": "user", "content": "synthetic"}], schema)
            payload = json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["response_format"]["schema"], schema)
            self.assertNotIn("tools", payload)
            client.chat([{"role": "user", "content": "synthetic"}], [])
            self.assertEqual(json.loads(request.call_args.args[0].data)["response_format"],
                             {"type": "text", "mime_type": "application/json"})

    def test_missing_key_and_http_errors_are_actionable_without_exposing_key(self):
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            GeminiClient("", "test")
        for status in (400, 401, 403, 404, 429):
            with self.subTest(status=status):
                body = io.BytesIO(json.dumps({"error": {"message": "rejected fake-private-key"}}).encode())
                error = HTTPError("https://example", status, "", {}, body)
                with patch("src.service.gemini.urlopen", side_effect=error):
                    with self.assertRaisesRegex(GeminiError, f"HTTP {status}") as caught:
                        GeminiClient("fake-private-key", "test").chat([], [])
                self.assertNotIn("fake-private-key", str(caught.exception))
                self.assertTrue(body.closed)

    def test_large_memory_constraints_are_checked_by_application_after_compact_generation(self):
        schema = {"type": "object", "required": ["refs"], "properties": {
            "refs": {"type": "array", "minItems": 1, "maxItems": 20, "items": {
                "type": "object", "enum": [{"turn_id": "known", "message_id": "known"}],
                "properties": {"turn_id": {"type": "string", "maxLength": 1000},
                               "status": {"enum": ["completed", "blocked"]}}}}}}
        compact = _compact_schema(schema)
        self.assertEqual(compact["required"], ["refs"])
        self.assertNotIn("maxItems", compact["properties"]["refs"])
        item = compact["properties"]["refs"]["items"]
        self.assertNotIn("enum", item)
        self.assertEqual(item["properties"]["status"]["enum"], ["completed", "blocked"])
        self.assertIn("enum", schema["properties"]["refs"]["items"])

    def test_provider_config_selects_gemini_model(self):
        with patch.dict("os.environ", {"MODEL_PROVIDER": "gemini", "GEMINI_API_KEY": "fake-key"}, clear=True), patch(
                "src.common.config._load_dotenv"):
            settings = Settings.from_env()
        self.assertEqual(settings.model, "gemini-3.5-flash-lite")
        self.assertIsInstance(_model_client(settings), GeminiClient)
        self.assertNotIn("fake-key", repr(settings))

    def test_cli_uses_gemini_through_normal_entry_point(self):
        settings = Settings("http://unused", "gemini-3.5-flash-lite", None, 5, "INFO",
                            memory_enabled=False, scheduler_enabled=False, subagent_enabled=False,
                            model_provider="gemini", gemini_api_key="fake-key")
        with patch("src.application.cli.Settings.from_env", return_value=settings), patch(
                "src.application.cli.configure_logging"), patch("src.application.cli._enable_line_editing"), patch(
                "builtins.input", side_effect=["你好", "/exit"]), patch(
                "src.service.gemini.urlopen", return_value=Response(output("你好！"))) as request, patch(
                "sys.stdout", new_callable=io.StringIO) as terminal:
            main()
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["model"], "gemini-3.5-flash-lite")
        self.assertIn("新会话", terminal.getvalue())
        self.assertIn("你好！", terminal.getvalue())
        self.assertIn("write_file", {tool["name"] for tool in payload["tools"]})

    def test_incomplete_call_history_is_rejected_without_network(self):
        message = {"role": "assistant", "provider_data": {"provider": "gemini", "steps": [
            {"type": "function_call", "id": "one", "name": "write_file", "arguments": {}}]}}
        with patch("src.service.gemini.urlopen") as request:
            with self.assertRaisesRegex(GeminiError, "缺少结果"):
                GeminiClient("fake-key", "test").chat([message], [])
        request.assert_not_called()
