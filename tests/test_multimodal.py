import base64
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from src.application.agent import Agent
from src.application.cli import _show_tool_event, parse_inline_media_input, parse_multimodal_input, parse_voice_input
from src.application.memory_manager import MemoryManager
from src.common.media import (
    MediaError,
    MediaStore,
    capture_clipboard_image,
    extract_inline_media_paths,
    extract_user_mentioned_directories,
)
from src.domain import ToolExecutionEvent
from src.service.gemini import GeminiClient
from src.service.memory_store import JsonMemoryStore
from src.service.ollama import OllamaClient, OllamaError
from src.service.speech import AudioRecorder, FasterWhisperSTT, MacOSTTS, SpeechError, clean_for_speech
from src.tools.read_image import ReadImageTool
from src.tools.read_only import ProjectFilesTool
from src.tools.read_pdf import ReadPdfTool


def make_png_bytes(width: int = 32, height: int = 24, color=(20, 120, 220), mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(json.dumps(data).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Phase1VisionTests(unittest.TestCase):
    def test_media_store_resizes_validates_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            store = MediaStore(Path(td), max_edge=64, max_bytes=200_000)
            rgb_ref = store.ingest_image_bytes(make_png_bytes(160, 80, (10, 20, 30)), source="user_file", original_name="big.png")
            self.assertEqual(rgb_ref["mime_type"], "image/jpeg")
            self.assertEqual((rgb_ref["width"], rgb_ref["height"]), (64, 32))
            self.assertTrue(rgb_ref["path"].startswith("attachments/"))
            mime, b64 = store.load_base64(rgb_ref)
            self.assertEqual(mime, "image/jpeg")
            self.assertGreater(len(base64.b64decode(b64)), 0)

            rgba_ref = store.ingest_image_bytes(
                make_png_bytes(30, 30, (10, 20, 30, 128), mode="RGBA"), source="user_file", original_name="alpha.png"
            )
            self.assertEqual(rgba_ref["mime_type"], "image/png")

            with self.assertRaises(MediaError):
                store.ingest_image_bytes(b"not an image", source="user_file", original_name="bad.png")
            with self.assertRaises(MediaError):
                store.resolve({"path": "../etc/passwd"})
            with self.assertRaises(MediaError):
                store.resolve({"path": "memory.json"})

    def test_memory_persists_only_refs_degrades_old_turns_and_purges_attachments(self):
        with tempfile.TemporaryDirectory() as td:
            mem_dir = Path(td)
            media = MediaStore(mem_dir, max_edge=64)
            with JsonMemoryStore(mem_dir) as store:
                memory = MemoryManager(
                    "system", store, max_images_per_request=2, history_image_turns=1, media_store=media
                )
                att1 = media.ingest_image_bytes(make_png_bytes(16, 16), source="user_file", original_name="one.png")
                att2 = media.ingest_image_bytes(make_png_bytes(16, 16), source="user_file", original_name="two.png")
                att3 = media.ingest_image_bytes(make_png_bytes(16, 16), source="user_file", original_name="three.png")

                memory.begin_turn("看图一", attachments=[att1])
                memory.append_message({"role": "assistant", "content": "图一是蓝色。"})
                memory.finish_turn("completed")

                memory.begin_turn("看图二", attachments=[att2])
                memory.append_message({"role": "assistant", "content": "图二也是蓝色。"})
                memory.finish_turn("completed")

                memory.begin_turn("看图三", attachments=[att3])
                ctx = memory.build_context([])
                # Turn 1 is older than history_image_turns=1 -> degraded to text placeholder.
                turn1_msg = next(m for m in ctx if "看图一" in m.get("content", ""))
                self.assertNotIn("attachments", turn1_msg)
                self.assertIn("one.png", turn1_msg["content"])
                # Turn 2 and Turn 3 keep attachments (total 2 <= max_images_per_request=2).
                attached_names = [a["original_name"] for m in ctx for a in m.get("attachments", [])]
                self.assertEqual(attached_names, ["two.png", "three.png"])

                # Ensure memory.json contains no base64 and fragments strip attachments.
                raw_json = (mem_dir / "memory.json").read_text(encoding="utf-8")
                self.assertNotIn("base64", raw_json)
                for fragment in memory._fragments(memory.state.recent_turns[0]):
                    self.assertTrue(all("attachments" not in m for m in fragment["messages"]))

                # Missing file on disk degrades gracefully instead of raising.
                media.resolve(att2).unlink()
                ctx2 = memory.build_context([])
                attached_names2 = [a["original_name"] for m in ctx2 for a in m.get("attachments", [])]
                self.assertEqual(attached_names2, ["three.png"])

                memory.finish_turn("completed")
                failures = memory.clear_all()
                self.assertEqual(failures, [])
                self.assertFalse((mem_dir / "attachments").exists())

    def test_ollama_and_gemini_encode_image_attachments(self):
        with tempfile.TemporaryDirectory() as td:
            media = MediaStore(Path(td), max_edge=64)
            att = media.ingest_image_bytes(make_png_bytes(20, 20), source="user_file", original_name="sample.png")
            messages = [{"role": "user", "content": "描述图片", "attachments": [att]}]

            with patch("src.service.ollama.urlopen", return_value=Response({"message": {"role": "assistant", "content": "ok"}})) as req:
                OllamaClient("http://local", "vision-model", media_store=media).chat(messages, [])
            payload = json.loads(req.call_args.args[0].data)
            self.assertNotIn("attachments", payload["messages"][0])
            self.assertEqual(len(payload["messages"][0]["images"]), 1)
            self.assertGreater(len(base64.b64decode(payload["messages"][0]["images"][0])), 0)
            # Caller messages must not be mutated.
            self.assertIn("attachments", messages[0])

            with self.assertRaises(OllamaError):
                OllamaClient("http://local", "vision-model").chat(messages, [])

            gemini_out = {"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "ok"}]}]}
            with patch("src.service.gemini.urlopen", return_value=Response(gemini_out)) as greq:
                GeminiClient("fake-key", "gemini-3.5-flash-lite", media_store=media).chat(messages, [])
            gpayload = json.loads(greq.call_args.args[0].data)
            blocks = gpayload["input"][0]["content"]
            self.assertEqual(blocks[0], {"type": "text", "text": "描述图片"})
            self.assertEqual(blocks[1]["type"], "image")
            self.assertEqual(blocks[1]["mime_type"], "image/jpeg")
            self.assertGreater(len(base64.b64decode(blocks[1]["data"])), 0)

    def test_cli_img_and_paste_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img1 = root / "my shot.png"
            img2 = root / "two.png"
            img1.write_bytes(make_png_bytes(24, 24))
            img2.write_bytes(make_png_bytes(24, 24))
            media = MediaStore(root / "mem")

            self.assertIsNone(parse_multimodal_input("普通对话", media))

            q1, atts1 = parse_multimodal_input(f'/img "{img1}" 看看这张图', media)
            self.assertEqual(q1, "看看这张图")
            self.assertEqual(len(atts1), 1)

            q2, atts2 = parse_multimodal_input(f'/img "{img1}" "{img2}" -- 对比两张图', media, max_images=4)
            self.assertEqual(q2, "对比两张图")
            self.assertEqual(len(atts2), 2)

            with self.assertRaises(MediaError):
                parse_multimodal_input(f'/img "{img1}" "{img2}" -- 太多了', media, max_images=1)

            fake_att = media.ingest_image_bytes(make_png_bytes(16, 16), source="clipboard", original_name="clipboard.png")
            with patch("src.application.cli.capture_clipboard_image", return_value=fake_att):
                qp, attsp = parse_multimodal_input("/paste 这是什么报错", media)
            self.assertEqual(qp, "这是什么报错")
            self.assertEqual(len(attsp), 1)

            with patch("shutil.which", return_value=None), patch("sys.platform", "linux"):
                with self.assertRaises(MediaError):
                    capture_clipboard_image(media)


class Phase2ReadImageTests(unittest.TestCase):
    def test_read_image_tool_enforces_workspace_security_and_validates_files(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as outside:
            root = Path(td)
            (root / "docs").mkdir()
            (root / "docs" / "chart.png").write_bytes(make_png_bytes(40, 30))
            (root / "docs" / "note.txt").write_text("hello", encoding="utf-8")
            (root / ".env").write_bytes(make_png_bytes(16, 16))
            (root / "memory").mkdir()
            (root / "memory" / "secret.png").write_bytes(make_png_bytes(16, 16))
            ext = Path(outside) / "escape.png"
            ext.write_bytes(make_png_bytes(16, 16))
            (root / "link.png").symlink_to(ext)

            files = ProjectFilesTool(root)
            media = MediaStore(root / "mem_store")
            tool = ReadImageTool(files, media)

            ok = tool.run(path="docs/chart.png")
            self.assertNotIn("error", ok)
            self.assertEqual(ok["path"], "docs/chart.png")
            self.assertEqual(len(ok["_attachments"]), 1)

            for bad in ("../escape.png", str(ext), "link.png", ".env", "memory/secret.png", "docs/note.txt", "missing.png"):
                with self.subTest(bad=bad):
                    res = tool.run(path=bad)
                    self.assertIn("error", res)
                    self.assertNotIn("_attachments", res)

    def test_agent_injects_tool_images_after_contiguous_tool_batch_and_enforces_limit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.png").write_bytes(make_png_bytes(20, 20))
            (root / "b.png").write_bytes(make_png_bytes(20, 20))
            (root / "c.png").write_bytes(make_png_bytes(20, 20))
            files = ProjectFilesTool(root)
            media = MediaStore(root / "mem")
            tool = ReadImageTool(files, media)
            memory = MemoryManager("system", max_images_per_request=2, media_store=media)

            seen_messages = []

            class FakeModel:
                def __init__(self):
                    self.calls = 0

                def chat(self, messages, tools):
                    self.calls += 1
                    seen_messages.append(messages)
                    if self.calls == 1:
                        return {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"function": {"name": "read_image", "arguments": {"path": "a.png"}}},
                                    {"function": {"name": "read_image", "arguments": {"path": "b.png"}}},
                                    {"function": {"name": "read_image", "arguments": {"path": "c.png"}}},
                                ],
                            }
                        }
                    return {"message": {"role": "assistant", "content": "已查看前两张图片。"}}

            agent = Agent(FakeModel(), [tool], "system", memory=memory)
            reply = agent.ask("看看工作区里的三张图")
            self.assertEqual(reply, "已查看前两张图片。")
            # Second model call must see contiguous tool results followed by one user observation with 2 images.
            second = seen_messages[1]
            tool_indices = [idx for idx, m in enumerate(second) if m["role"] == "tool"]
            self.assertEqual(len(tool_indices), 3)
            self.assertEqual(tool_indices, list(range(tool_indices[0], tool_indices[0] + 3)))
            # Internal _attachments must never leak into stored tool JSON text.
            for idx in tool_indices:
                self.assertNotIn("_attachments", second[idx]["content"])
            self.assertIn("attachment_limit", second[tool_indices[2]]["content"])
            obs = second[tool_indices[-1] + 1]
            self.assertEqual(obs["role"], "user")
            self.assertEqual([a["original_name"] for a in obs["attachments"]], ["a.png", "b.png"])

    def test_cli_read_image_summary(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            _show_tool_event(ToolExecutionEvent("started", 1, "read_image", {"path": "secret/a.png"}))
            _show_tool_event(ToolExecutionEvent("completed", 1, "read_image", {}, {"width": 100, "height": 50}))
        text = out.getvalue()
        self.assertIn("读取图片", text)
        self.assertIn("100x50", text)
        self.assertNotIn("secret", text)


def make_hybrid_pdf(target: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=400)
    p1.insert_text((50, 80), "Release Code: SOLARIS-404\nBudget: 9500 JPY", fontsize=18)

    img = Image.new("RGB", (500, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 480, 180], fill=(30, 140, 70), outline=(0, 0, 0), width=4)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
    except Exception:
        font = ImageFont.load_default()
    draw.text((55, 75), "CHART: TITAN-88", fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    p2 = doc.new_page(width=595, height=400)
    p2.insert_image(pymupdf.Rect(40, 40, 540, 240), stream=buf.getvalue())
    doc.save(str(target))
    doc.close()


class Phase3ReadPdfTests(unittest.TestCase):
    def test_read_pdf_info_text_render_and_security(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as outside:
            root = Path(td)
            (root / "docs").mkdir()
            pdf_path = root / "docs" / "report.pdf"
            make_hybrid_pdf(pdf_path)
            (root / "docs" / "fake.pdf").write_text("not a pdf", encoding="utf-8")
            ext_pdf = Path(outside) / "external.pdf"
            make_hybrid_pdf(ext_pdf)
            (root / "link.pdf").symlink_to(ext_pdf)

            files = ProjectFilesTool(root)
            media = MediaStore(root / "mem")
            tool = ReadPdfTool(files, media, max_render_pages=2)

            info = tool.run(action="info", path="docs/report.pdf")
            self.assertEqual(info["page_count"], 2)
            self.assertFalse(info["pages_overview"][0]["likely_visual"])
            self.assertTrue(info["pages_overview"][1]["likely_visual"])

            txt = tool.run(action="text", path="docs/report.pdf", start_page=1, end_page=1)
            self.assertIn("SOLARIS-404", txt["pages"][0]["text"])
            self.assertEqual(txt["next_page"], 2)

            rendered = tool.run(action="render", path="docs/report.pdf", start_page=2, end_page=2, dpi=120)
            self.assertEqual(len(rendered["rendered_pages"]), 1)
            self.assertEqual(rendered["_attachments"][0]["page"], 2)
            self.assertTrue(media.exists(rendered["_attachments"][0]))

            # Limits and security boundaries.
            self.assertIn("error", tool.run(action="text", path="docs/report.pdf", start_page=1, end_page=5))
            self.assertIn("error", tool.run(action="render", path="docs/report.pdf", start_page=1, end_page=2, dpi=300))
            for bad in ("docs/fake.pdf", "link.pdf", str(ext_pdf), "../external.pdf", "missing.pdf"):
                with self.subTest(bad=bad):
                    self.assertIn("error", tool.run(action="info", path=bad))

            # Explicit CLI /pdf allows external PDF in place without copying into workspace.
            prompt, atts = parse_multimodal_input(f'/pdf "{ext_pdf}" 读取两页内容', media, pdf_tool=tool)
            self.assertEqual(atts, [])
            self.assertIn("read_pdf", prompt)
            self.assertIn("pdf_ref:", prompt)
            self.assertFalse((root / "mem" / "attachments" / "pdfs").exists())
            key = next(k for k in tool._authorized if k.startswith("pdf_ref:"))
            auth_txt = tool.run(action="text", path=key, start_page=1, end_page=1)
            self.assertIn("SOLARIS-404", auth_txt["pages"][0]["text"])

    def test_cli_read_pdf_summaries(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            _show_tool_event(ToolExecutionEvent("started", 1, "read_pdf", {"action": "render"}))
            _show_tool_event(ToolExecutionEvent("completed", 1, "read_pdf", {}, {"rendered_pages": [{"page": 2}]}))
            _show_tool_event(ToolExecutionEvent("completed", 1, "read_pdf", {}, {"pages": [{"page": 1}], "truncated": False}))
            _show_tool_event(ToolExecutionEvent("completed", 1, "read_pdf", {}, {"page_count": 5}))
        text = out.getvalue()
        self.assertIn("渲染 PDF 页面", text)
        self.assertIn("第 2 页", text)
        self.assertIn("已返回 1 页内容", text)
        self.assertIn("共 5 页", text)


class Phase4VoiceTests(unittest.TestCase):
    def test_clean_for_speech_strips_markdown_and_urls(self):
        raw = "## 标题\n请看 [文档](https://example.com/a) 和 https://example.com/b\n```python\nprint(1)\n```\n**重点**结束"
        cleaned = clean_for_speech(raw)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("print(1)", cleaned)
        self.assertIn("文档", cleaned)
        self.assertIn("代码块略", cleaned)
        self.assertIn("重点", cleaned)

    def test_faster_whisper_stt_validates_and_transcribes_with_mock_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav = root / "sample.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 100)
            bad_ext = root / "note.txt"
            bad_ext.write_text("hi", encoding="utf-8")

            stt = FasterWhisperSTT("base", language="zh")
            fake_model = MagicMock()
            fake_model.transcribe.return_value = (
                [SimpleNamespace(text="你好"), SimpleNamespace(text="世界")],
                SimpleNamespace(language="zh", duration=2.345),
            )
            with patch.object(stt, "_load_model", return_value=fake_model):
                res = stt.transcribe_file(wav)
            self.assertEqual(res, {"text": "你好 世界", "language": "zh", "duration": 2.35})

            with self.assertRaises(SpeechError):
                stt.transcribe_file(root / "missing.wav")
            with self.assertRaises(SpeechError):
                stt.transcribe_file(bad_ext)

            fake_model.transcribe.return_value = ([], SimpleNamespace(language="zh", duration=0.5))
            with patch.object(stt, "_load_model", return_value=fake_model):
                with self.assertRaises(SpeechError):
                    stt.transcribe_file(wav)

    def test_recorder_and_tts_lifecycle_and_cli_voice_commands(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav = root / "rec.wav"

            class FakeProc:
                def __init__(self):
                    self.terminated = False
                    self.signaled = False
                    self._done = False

                def poll(self):
                    return 0 if self._done else None

                def send_signal(self, _sig):
                    self.signaled = True
                    self._done = True

                def terminate(self):
                    self.terminated = True
                    self._done = True

                def wait(self, timeout=None):
                    self._done = True
                    return 0

            proc = FakeProc()

            def fake_popen(cmd, **kwargs):
                wav.write_bytes(b"RIFF" + b"\x00" * 100)
                return proc

            recorder = AudioRecorder(max_seconds=10)
            with patch("shutil.which", return_value="/usr/local/bin/ffmpeg"), patch(
                "sys.platform", "darwin"
            ), patch("subprocess.Popen", side_effect=fake_popen):
                out = recorder.record_until_enter(wav, wait_stop=lambda: None)
            self.assertEqual(out, wav)
            self.assertTrue(proc.signaled)

            tts_proc1, tts_proc2 = FakeProc(), FakeProc()
            tts = MacOSTTS(enabled=True, voice="Tingting")
            with patch("shutil.which", return_value="/usr/bin/say"), patch(
                "subprocess.Popen", side_effect=[tts_proc1, tts_proc2]
            ) as popen_mock:
                tts.speak("第一句")
                tts.speak("第二句")
                tts.close()
            self.assertTrue(tts_proc1.terminated)
            self.assertTrue(tts_proc2.terminated)
            self.assertEqual(popen_mock.call_args_list[0].args[0][:3], ["/usr/bin/say", "-v", "Tingting"])

            # CLI /tts, /audio, /voice parsing.
            fake_stt = MagicMock()
            fake_stt.transcribe_file.return_value = {"text": "帮我算三加五", "language": "zh", "duration": 1.5}
            fake_rec = MagicMock()

            self.assertEqual(parse_voice_input("/tts on", fake_stt, fake_rec, tts), ("", False))
            self.assertTrue(tts.enabled)
            self.assertEqual(parse_voice_input("/tts off", fake_stt, fake_rec, tts), ("", False))
            self.assertFalse(tts.enabled)

            prompt, send = parse_voice_input(f'/audio "{wav}" 请回答', fake_stt, fake_rec, tts)
            self.assertTrue(send)
            self.assertIn("帮我算三加五", prompt)
            self.assertIn("请回答", prompt)

            prompt_v, send_v = parse_voice_input("/voice", fake_stt, fake_rec, tts, confirm_input=lambda _: "")
            self.assertTrue(send_v)
            self.assertEqual(prompt_v, "帮我算三加五")

            prompt_e, send_e = parse_voice_input("/voice", fake_stt, fake_rec, tts, confirm_input=lambda _: "改为三乘五")
            self.assertTrue(send_e)
            self.assertEqual(prompt_e, "改为三乘五")

            self.assertEqual(
                parse_voice_input("/voice", fake_stt, fake_rec, tts, confirm_input=lambda _: "/cancel"),
                ("", False),
            )

    def test_inline_media_path_auto_detection_without_slash_commands(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cn_dir = root / "工作" / "My Folder"
            cn_dir.mkdir(parents=True)
            jpg = cn_dir / "IMG_1959.JPG"
            jpg.write_bytes(make_png_bytes(32, 24))
            pdf = cn_dir / "demo.PDF"
            make_hybrid_pdf(pdf)
            wav = cn_dir / "clip.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 100)
            pyfile = cn_dir / "code.py"
            pyfile.write_text("print(1)\n", encoding="utf-8")

            # Non-media, URLs, and missing paths are untouched.
            for plain in (
                f"查看 {pyfile} 的代码",
                "https://example.com/path/IMG_1959.JPG 这是什么",
                "/nonexistent/path/IMG_1959.JPG 存在吗",
            ):
                with self.subTest(plain=plain):
                    cleaned, matches = extract_inline_media_paths(plain)
                    self.assertEqual(cleaned, plain)
                    self.assertEqual(matches, [])

            # Backslash-escaped spaces and uppercase .JPG are detected cleanly.
            escaped_jpg = str(jpg).replace(" ", r"\ ")
            media = MediaStore(root / "os_tmp")
            pdf_tool = ReadPdfTool(ProjectFilesTool(root), media)
            fake_stt = MagicMock()
            fake_stt.transcribe_file.return_value = {"text": "音频内容测试", "language": "zh", "duration": 1.2}

            prompt, atts = parse_inline_media_input(
                f"{escaped_jpg}  这张图写了什么", media, pdf_tool=pdf_tool, stt=fake_stt
            )
            self.assertEqual(len(atts), 1)
            self.assertIn("[图片：IMG_1959.JPG]", prompt)
            self.assertIn("这张图写了什么", prompt)
            self.assertNotIn(str(cn_dir), prompt)

            # Inline path with trailing Chinese punctuation + PDF zero-copy.
            prompt_pdf, atts_pdf = parse_inline_media_input(
                f'帮我读一下 "{pdf}"，总结重点', media, pdf_tool=pdf_tool, stt=fake_stt
            )
            self.assertEqual(atts_pdf, [])
            self.assertIn("pdf_ref:", prompt_pdf)
            self.assertIn("总结重点", prompt_pdf)
            self.assertFalse((root / "os_tmp" / "attachments" / "pdfs").exists())

            # Inline audio path triggers offline STT.
            prompt_audio, atts_audio = parse_inline_media_input(
                f'"{wav}" 总结一下', media, pdf_tool=pdf_tool, stt=fake_stt
            )
            self.assertEqual(atts_audio, [])
            self.assertIn("音频内容测试", prompt_audio)
            self.assertIn("总结一下", prompt_audio)

            # Path-only input gets a sensible default prompt.
            prompt_only, atts_only = parse_inline_media_input(
                f'"{jpg}"', media, pdf_tool=pdf_tool, stt=fake_stt
            )
            self.assertEqual(len(atts_only), 1)
            self.assertIn("请描述并分析图片中的内容", prompt_only)

    def test_authorized_external_directory_reads_images_and_pdfs_in_place(self):
        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as ext_dir, tempfile.TemporaryDirectory() as other_dir:
            ws = Path(ws_dir)
            ext = Path(ext_dir) / "告警预聚合"
            ext.mkdir()
            img = ext / "IMG_1959.JPG"
            img.write_bytes(make_png_bytes(40, 30))
            pdf = ext / "doc.pdf"
            make_hybrid_pdf(pdf)
            secret = ext / ".env"
            secret.write_bytes(make_png_bytes(16, 16))
            other_img = Path(other_dir) / "unmentioned.jpg"
            other_img.write_bytes(make_png_bytes(16, 16))
            (ext / "escape.jpg").symlink_to(other_img)

            # Directory extraction ignores / and ~, detects existing external dir.
            dirs = extract_user_mentioned_directories(f"告诉我 {ext} 这里面写了什么，不要看 / 和 ~/")
            self.assertEqual(dirs, [ext.resolve()])

            files = ProjectFilesTool(ws)
            media = MediaStore(Path(other_dir) / "os_tmp")
            img_tool = ReadImageTool(files, media)
            pdf_tool = ReadPdfTool(files, media)
            img_tool.authorize_directory(ext)
            pdf_tool.authorize_directory(ext)

            ok_img = img_tool.run(path=str(img))
            self.assertNotIn("error", ok_img)
            self.assertEqual(len(ok_img["_attachments"]), 1)

            ok_pdf = pdf_tool.run(action="text", path=str(pdf), start_page=1, end_page=1)
            self.assertNotIn("error", ok_pdf)
            self.assertIn("SOLARIS-404", ok_pdf["pages"][0]["text"])

            # Unmentioned external dirs, symlink escapes, and sensitive files stay blocked.
            self.assertIn("error", img_tool.run(path=str(other_img)))
            self.assertIn("error", img_tool.run(path=str(ext / "escape.jpg")))
            self.assertIn("error", img_tool.run(path=str(secret)))
            # Nothing copied into workspace.
            self.assertEqual(list(ws.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
