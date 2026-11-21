import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from src.service.ollama import OllamaClient, OllamaError


class OllamaErrorTests(unittest.TestCase):
    def test_structured_requests_use_schema_without_changing_normal_chat(self):
        schema = {"type": "object", "properties": {"facts": {"type": "array"}}}
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
        with patch("src.service.ollama.urlopen", side_effect=lambda *a, **k: Response(b'{"message":{"content":"{}"}}')) as request:
            client = OllamaClient("http://server", "local", timeout=17)
            client.chat_structured([], schema)
            payload = json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["format"], schema)
            self.assertEqual(payload["tools"], [])
            self.assertIs(payload["think"], False)
            self.assertEqual(payload["options"]["temperature"], 0)
            self.assertEqual(request.call_args.kwargs["timeout"], 17)
            client.chat([], [])
            self.assertNotIn("format", json.loads(request.call_args.args[0].data))
            OllamaClient("http://server", "test-cloud").chat_structured([], schema)
            self.assertEqual(json.loads(request.call_args.args[0].data)["format"], "json")

    def test_http_errors_report_status_and_server_reason(self):
        for status, reason in (
            (404, "model 'missing:Q4_K_M' not found"),
            (400, "model does not support tools"),
            (402, "Payment Required"),
        ):
            with self.subTest(status=status):
                body = io.BytesIO(json.dumps({"error": reason}).encode())
                error = HTTPError("http://server/api/chat", status, "Error", {}, body)
                with patch("src.service.ollama.urlopen", side_effect=error):
                    with self.assertRaises(OllamaError) as caught:
                        OllamaClient("http://server", "missing").chat([], [])
                self.assertIn(f"HTTP {status}", str(caught.exception))
                self.assertIn(reason, str(caught.exception))
                self.assertNotIn("无法连接", str(caught.exception))
                self.assertTrue(body.closed)

    def test_http_error_body_is_bounded_and_redacted(self):
        body = io.BytesIO(json.dumps({"error": "token=private-value\n" + "x" * 2000}).encode())
        with patch("src.service.ollama.urlopen", side_effect=HTTPError("http://server", 500, "", {}, body)):
            with self.assertRaises(OllamaError) as caught:
                OllamaClient("http://server", "test").chat([], [])
        message = str(caught.exception)
        self.assertNotIn("private-value", message)
        self.assertNotIn("\n", message)
        self.assertIn("[REDACTED]", message)
        self.assertLess(len(message), 600)

    def test_non_json_errors_still_report_http_status(self):
        for data in (b"<html>gateway error</html>", b"[]", b'{"error": 123}', b"x" * 20000):
            with self.subTest(data=data[:20]):
                error = HTTPError("http://server", 502, "", {}, io.BytesIO(data))
                with patch("src.service.ollama.urlopen", side_effect=error):
                    with self.assertRaisesRegex(OllamaError, "HTTP 502"):
                        OllamaClient("http://server", "test").chat([], [])

    def test_connection_errors_remain_connection_errors(self):
        with patch("src.service.ollama.urlopen", side_effect=URLError("Connection refused")):
            with self.assertRaisesRegex(OllamaError, "无法连接 Ollama"):
                OllamaClient("http://server", "test").chat([], [])
