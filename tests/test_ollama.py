import io
import json
import ssl
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from src.application.cli import _model_client
from src.common.config import Settings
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

    def test_timeout_error_raises_ollama_error(self):
        with patch("src.service.ollama.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaisesRegex(OllamaError, "超过 12 秒"):
                OllamaClient("http://server", "test", timeout=12).chat([], [])

    def test_bearer_auth_trailing_slash_and_ssl_context(self):
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with patch("src.service.ollama.urlopen", side_effect=lambda *a, **k: Response(b'{"message":{"content":"ok"}}')) as request:
            OllamaClient("https://proxy.example:31238/", "m", api_key="secret-bearer-val", verify_ssl=False).chat([], [])
            req = request.call_args.args[0]
            self.assertEqual(req.full_url, "https://proxy.example:31238/api/chat")
            self.assertEqual(req.get_header("Authorization"), "Bearer secret-bearer-val")
            ctx = request.call_args.kwargs["context"]
            self.assertEqual(ctx.verify_mode, ssl.CERT_NONE)
            self.assertFalse(ctx.check_hostname)

            OllamaClient("https://proxy.example:31238", "m", verify_ssl=True).chat([], [])
            req = request.call_args.args[0]
            self.assertIsNone(req.get_header("Authorization"))
            ctx = request.call_args.kwargs["context"]
            self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(ctx.check_hostname)

            OllamaClient("http://127.0.0.1:11434", "m").chat([], [])
            self.assertNotIn("context", request.call_args.kwargs)

    def test_api_key_is_redacted_from_http_error_even_without_prefix(self):
        body = io.BytesIO(json.dumps({"error": "invalid key secret-xyz-999"}).encode())
        with patch("src.service.ollama.urlopen", side_effect=HTTPError("https://proxy", 401, "", {}, body)):
            with self.assertRaises(OllamaError) as caught:
                OllamaClient("https://proxy", "test", api_key="secret-xyz-999", verify_ssl=False).chat([], [])
        self.assertIn("HTTP 401", str(caught.exception))
        self.assertNotIn("secret-xyz-999", str(caught.exception))
        self.assertIn("[REDACTED]", str(caught.exception))

    def test_settings_and_model_client_forward_ollama_auth_and_ssl_flags(self):
        env = {
            "MODEL_PROVIDER": "ollama",
            "OLLAMA_HOST": "https://proxy.example:31238/",
            "OLLAMA_MODEL": "demo:q4",
            "OLLAMA_API_KEY": "secret-ollama-token",
            "OLLAMA_VERIFY_SSL": "false",
            "OLLAMA_NUM_CTX": "32768",
        }
        with patch.dict("os.environ", env, clear=True), patch("src.common.config._load_dotenv"):
            settings = Settings.from_env()
        self.assertEqual(settings.ollama_host, "https://proxy.example:31238")
        self.assertEqual(settings.model, "demo:q4")
        self.assertEqual(settings.ollama_api_key, "secret-ollama-token")
        self.assertFalse(settings.ollama_verify_ssl)
        self.assertEqual(settings.ollama_num_ctx, 32768)
        self.assertEqual(settings.ollama_timeout, 600)
        self.assertNotIn("secret-ollama-token", repr(settings))
        client = _model_client(settings)
        self.assertIsInstance(client, OllamaClient)
        self.assertEqual(client.api_key, "secret-ollama-token")
        self.assertFalse(client.verify_ssl)
        self.assertEqual(client.num_ctx, 32768)
        self.assertEqual(client.timeout, 600)

        with patch.dict("os.environ", {"MODEL_PROVIDER": "ollama", "OLLAMA_TIMEOUT": "900"}, clear=True), patch(
            "src.common.config._load_dotenv"
        ):
            custom = Settings.from_env()
        self.assertEqual(custom.ollama_timeout, 900)
        self.assertEqual(_model_client(custom).timeout, 900)
        self.assertEqual(_model_client(custom, timeout=45).timeout, 45)

    def test_num_predict_and_think_options(self):
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        env = {
            "MODEL_PROVIDER": "ollama",
            "OLLAMA_NUM_CTX": "32768",
            "OLLAMA_NUM_PREDICT": "4096",
            "OLLAMA_THINK": "false",
        }
        with patch.dict("os.environ", env, clear=True), patch("src.common.config._load_dotenv"):
            settings = Settings.from_env()
        self.assertEqual(settings.ollama_num_predict, 4096)
        self.assertIs(settings.ollama_think, False)
        client = _model_client(settings)
        with patch("src.service.ollama.urlopen", side_effect=lambda *a, **k: Response(b'{"message":{"content":"ok"}}')) as req:
            client.chat([], [])
            payload = json.loads(req.call_args.args[0].data)
            self.assertEqual(payload["options"], {"num_ctx": 32768, "num_predict": 4096})
            self.assertIs(payload["think"], False)
        with patch.dict("os.environ", {"OLLAMA_THINK": "auto"}, clear=True), patch("src.common.config._load_dotenv"):
            self.assertIsNone(Settings.from_env().ollama_think)
        with patch.dict("os.environ", {"OLLAMA_THINK": "maybe"}, clear=True), patch("src.common.config._load_dotenv"):
            with self.assertRaisesRegex(ValueError, "OLLAMA_THINK"):
                Settings.from_env()

    def test_num_ctx_is_included_in_chat_and_structured_options(self):
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        with patch("src.service.ollama.urlopen", side_effect=lambda *a, **k: Response(b'{"message":{"content":"{}"}}')) as request:
            client = OllamaClient("http://server", "m", num_ctx=32768)
            client.chat([], [])
            self.assertEqual(json.loads(request.call_args.args[0].data)["options"], {"num_ctx": 32768})
            client.chat_structured([], schema)
            self.assertEqual(
                json.loads(request.call_args.args[0].data)["options"],
                {"temperature": 0, "num_ctx": 32768},
            )
            OllamaClient("http://server", "m").chat([], [])
            self.assertNotIn("options", json.loads(request.call_args.args[0].data))

    def test_invalid_ollama_num_ctx_raises_value_error(self):
        for bad in ("0", "-100", "abc"):
            with self.subTest(bad=bad), patch.dict("os.environ", {"OLLAMA_NUM_CTX": bad}, clear=True), patch(
                "src.common.config._load_dotenv"
            ):
                with self.assertRaisesRegex(ValueError, "OLLAMA_NUM_CTX"):
                    Settings.from_env()
