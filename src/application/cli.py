from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import shlex
import sqlite3
import sys
import tempfile
from pathlib import Path

from .agent import Agent, AgentStateError, CompletedTurnStorageError
from .memory_manager import MemoryManager
from .subagent import SubagentRunner
from ..tools.delegate_task import DelegateTaskTool
from ..common import Settings, configure_logging, load_system_prompt
from ..common.media import (
    MediaError,
    MediaStore,
    capture_clipboard_image,
    extract_inline_media_paths,
    extract_user_mentioned_directories,
)
from ..domain import ModelExecutionEvent, ToolExecutionEvent
from ..domain.memory import MemoryError
from ..domain.memory.state import StorageError
from ..service import OllamaClient, OllamaError, GeminiClient, GeminiError
from ..service.speech import AudioRecorder, FasterWhisperSTT, MacOSTTS, SpeechError
from ..service.memory_store import JsonMemoryStore
from ..service.memory_extractor import ModelMemoryExtractor
from ..tools import ShellTool, WebSearchTool, WebFetchTool
from ..tools.ask_user import AskUserTool
from ..tools.read_image import ReadImageTool
from ..tools.read_only import ProjectFilesTool
from ..tools.read_pdf import ReadPdfTool
from ..tools.run_python import RunPythonTool
from ..tools.schedule import ScheduleTool
from ..tools.skill_search import SkillSearchTool
from ..tools.write_file import WriteFileTool
from .scheduler import Scheduler
from ..service.notifications import NotificationDispatcher
from ..service.schedule_store import ScheduleStore


def _enable_line_editing() -> None:
    """Let readline/libedit edit whole Unicode characters before input decodes them."""
    try:
        import readline  # noqa: F401 — importing installs Python's input editor
    except ImportError:
        # Piped input and Python builds without readline keep the standard input path.
        pass


def _model_client(settings, *, model=None, timeout=None, json_mode=False, media_store=None):
    if settings.model_provider == "gemini":
        return GeminiClient(settings.gemini_api_key, model or settings.model,
                            timeout=180 if timeout is None else timeout, json_mode=json_mode, media_store=media_store)
    return OllamaClient(settings.ollama_host, model or settings.model,
                        timeout=settings.ollama_timeout if timeout is None else timeout, json_mode=json_mode,
                        api_key=settings.ollama_api_key,
                        verify_ssl=settings.ollama_verify_ssl,
                        num_ctx=settings.ollama_num_ctx,
                        num_predict=settings.ollama_num_predict,
                        think=settings.ollama_think,
                        media_store=media_store)


def _show_model_event(event: ModelExecutionEvent, debug: bool = False) -> None:
    print(f"[模型 · 第 {event.round_number} 轮] {'请求' if event.phase == 'requested' else '返回'}")


def _read_user_reply(message: str) -> str:
    print(f"\nAgent：{message}", flush=True)
    while True:
        try:
            reply = input("你（回复）：").strip()
        except UnicodeDecodeError:
            print("回复解码失败，请用 UTF-8 重新输入。")
            continue
        if reply == "/exit":
            raise EOFError
        if reply:
            return reply


def _show_tool_event(event: ToolExecutionEvent, debug: bool = False) -> None:
    if event.phase == "started":
        label = event.tool_name
        if event.tool_name == "project_files":
            action = event.arguments.get("action") if isinstance(event.arguments, dict) else None
            label = {"find": "查找文件", "search": "搜索文件内容", "read": "读取文件"}.get(action, "项目文件操作")
        elif event.tool_name == "read_image":
            label = "读取图片"
        elif event.tool_name == "read_pdf":
            action = event.arguments.get("action") if isinstance(event.arguments, dict) else None
            label = {"info": "查看 PDF 概览", "text": "读取 PDF 文本", "render": "渲染 PDF 页面"}.get(action, "读取 PDF")
        print(f"[工具调用 · 第 {event.round_number} 轮] {label}")
    else:
        result = event.result or {}
        if event.tool_name == "read_image":
            if "error" in result:
                print("[工具返回] 图片读取失败，错误详情已提供给模型。")
                return
            dims = f" {result['width']}x{result['height']}" if "width" in result and "height" in result else ""
            print(f"[工具返回] 图片读取：已加载{dims} 图片。")
            return
        if event.tool_name == "read_pdf":
            if "error" in result:
                print("[工具返回] PDF 读取失败，错误详情已提供给模型。")
                return
            if "rendered_pages" in result:
                pages = [str(p["page"]) for p in result["rendered_pages"]]
                print(f"[工具返回] PDF 渲染：已渲染第 {', '.join(pages)} 页图片。")
                return
            if "pages" in result:
                completeness = "当前仅返回部分页" if result.get("truncated") else "结果完整"
                print(f"[工具返回] PDF 文本：已返回 {len(result['pages'])} 页内容，{completeness}。")
                return
            if "page_count" in result:
                print(f"[工具返回] PDF 概览：共 {result['page_count']} 页。")
                return
            print("[工具返回] PDF 读取完成。")
            return
        if event.tool_name == "project_files":
            if "error" in result:
                print("[工具返回] 文件操作失败，错误详情已提供给模型。")
                return
            for key, label, description in (
                ("paths", "文件查找", "找到 {count} 个文件"),
                ("matches", "文件内搜索", "找到 {count} 处匹配"),
                ("lines", "文件读取", "已返回 {count} 行内容"),
            ):
                if isinstance(result.get(key), list):
                    detail = description.format(count=len(result[key]))
                    completeness = "当前仅返回部分结果" if result.get("truncated") else "结果完整"
                    print(f"[工具返回] {label}：{detail}，{completeness}。")
                    return
            print("[工具返回] 文件操作已返回，暂无可显示的结果摘要。")
            return
        status = {k: result[k] for k in ("exit_code", "timed_out", "stdout_truncated", "stderr_truncated") if k in result}
        if "results" in result:
            status["result_count"] = len(result["results"])
        if event.tool_name == "skill_search" and "status" in result:
            status["status"] = result["status"]
            if "skill" in result:
                status["skill"] = result["skill"]
        if "error" in result:
            status["error"] = "工具执行失败，详情已提供给模型"
            status["error_code"] = result.get("error_code", "tool_failed")
            status["retryable"] = result.get("retryable", False)
        print(f"[工具返回] {event.tool_name} {json.dumps(status, ensure_ascii=False)}")


def _show_subagent_event(event):
    print(f"[子 Agent · {event.parent_id} / {event.task_id}] {event.phase}: {event.status}")


def memory_command(text: str, memory: MemoryManager) -> bool:
    parts = text.split()
    if not parts or parts[0] not in {"/memory", "/task", "/reset"}:
        return False
    if parts == ["/reset"]:
        print("清除短期对话，未提取的事实不会保留；长期事实和任务记录保留。")
        memory.reset()
        print("短期对话已清除，继续旧任务前需核查状态和授权。")
    elif parts == ["/memory"]:
        print(json.dumps(memory.summary(), ensure_ascii=False, indent=2))
    elif parts == ["/memory", "facts"]:
        print(json.dumps(memory.state.facts, ensure_ascii=False, indent=2))
    elif parts == ["/memory", "tasks"]:
        print(json.dumps([t for t in memory.state.tasks if t["status"] not in {"completed", "cancelled"}], ensure_ascii=False, indent=2))
    elif len(parts) == 3 and parts[:2] == ["/memory", "fact"]:
        fact = next((f for f in memory.state.facts if f["id"] == parts[2]), None)
        if fact is None:
            raise MemoryError("事实ID不存在")
        print(json.dumps(fact, ensure_ascii=False, indent=2))
    elif len(parts) == 3 and parts[:2] == ["/memory", "forget"]:
        memory.forget_fact(parts[2])
        print("已删除该事实及其旧版本，并阻止旧轮次再次提取；短期对话和归档原文未物理擦除。")
    elif parts == ["/memory", "retry"]:
        memory.maintain_safely()
        print(json.dumps(memory.summary(), ensure_ascii=False, indent=2))
    elif parts == ["/memory", "clear-all"]:
        print("将清除短期对话、长期事实、任务、归档及迁移备份；不清除系统备份或外部模型数据。")
        if input("输入 CLEAR 确认：").strip() == "CLEAR":
            failures = memory.clear_all()
            print("逻辑清除完成，物理清理未完成：" + ", ".join(failures) if failures else "全部记忆及受控副本已清除。")
        else:
            print("已取消清除。")
    elif len(parts) == 3 and parts[:2] == ["/task", "use"]:
        memory.use_task(parts[2])
        print("已选择任务；执行前仍需检查实际状态。")
    elif len(parts) == 3 and parts[:2] == ["/task", "cancel"]:
        memory.cancel_task(parts[2])
        print("任务已取消。")
    else:
        print("未知记忆命令，请输入 /help。")
    return True


def schedule_command(text: str, tool: ScheduleTool | None) -> bool:
    parts = text.split()
    if not parts or parts[0] != "/schedule":
        return False
    if tool is None:
        print("计划任务功能未启用；设置 SCHEDULER_ENABLED=true 后重启。")
        return True
    if len(parts) == 2 and parts[1] == "list":
        result = tool.run(action="list")
    elif len(parts) == 2 and parts[1] == "now":
        result = tool.run(action="now")
    elif len(parts) == 3 and parts[1] == "get":
        result = tool.run(action="get", task_id=parts[2])
    elif len(parts) == 2 and parts[1] == "history":
        result = tool.run(action="history")
    elif len(parts) == 3 and parts[1] == "history":
        result = tool.run(action="history", task_id=parts[2])
    elif len(parts) == 3 and parts[1] in {"pause", "resume", "cancel"}:
        result = tool.run(action=parts[1], task_id=parts[2])
    else:
        print("用法：/schedule list|now|history [id]|get <id>|pause|resume|cancel <id>")
        return True
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return True


def _describe_attachments(attachments: list[dict]) -> str:
    parts = []
    for item in attachments:
        dims = f"{item['width']}x{item['height']}，" if "width" in item and "height" in item else ""
        parts.append(f"{item.get('original_name', 'image')}（{dims}{item.get('mime_type', 'image')}）")
    return "、".join(parts)


def parse_multimodal_input(
    text: str,
    media_store: MediaStore | None,
    *,
    max_images: int = 4,
    pdf_tool: ReadPdfTool | None = None,
) -> tuple[str, list[dict]] | None:
    if text == "/img" or text.startswith("/img "):
        if media_store is None:
            raise MediaError("多模态功能未启用；设置 MULTIMODAL_ENABLED=true 后重启。")
        raw = text[4:].strip()
        if not raw:
            raise MediaError("用法：/img <图片路径> [问题]；多图用 -- 分隔：/img 图1 图2 -- 问题")
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            raise MediaError("图片路径引号格式无效，请检查后重试") from exc
        if not tokens:
            raise MediaError("用法：/img <图片路径> [问题]")
        if "--" in tokens:
            sep = tokens.index("--")
            paths = tokens[:sep]
            question = " ".join(tokens[sep + 1:]).strip()
        else:
            paths = [tokens[0]]
            question = " ".join(tokens[1:]).strip()
        if not paths:
            raise MediaError("请至少提供一张图片路径")
        if len(paths) > max_images:
            raise MediaError(f"单次最多附加 {max_images} 张图片")
        attachments = [media_store.ingest_image_file(p, source="user_file") for p in paths]
        print(f"[附件] 已加载 {len(attachments)} 张图片：{_describe_attachments(attachments)}")
        return (question or "请描述并分析图片中的内容。"), attachments
    if text == "/paste" or text.startswith("/paste "):
        if media_store is None:
            raise MediaError("多模态功能未启用；设置 MULTIMODAL_ENABLED=true 后重启。")
        att = capture_clipboard_image(media_store)
        question = text[6:].strip() or "请描述并分析这张剪贴板图片的内容。"
        print(f"[附件] 已从剪贴板加载图片：{_describe_attachments([att])}")
        return question, [att]
    if text == "/pdf" or text.startswith("/pdf "):
        if media_store is None or pdf_tool is None:
            raise MediaError("多模态 PDF 功能未启用；设置 MULTIMODAL_ENABLED=true 后重启。")
        raw = text[4:].strip()
        if not raw:
            raise MediaError("用法：/pdf <PDF路径> [问题]")
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            raise MediaError("PDF 路径引号格式无效，请检查后重试") from exc
        if not tokens:
            raise MediaError("用法：/pdf <PDF路径> [问题]")
        pdf_path = tokens[0]
        question = " ".join(tokens[1:]).strip() or "请总结这份 PDF 文档的主要内容。"
        auth = pdf_tool.authorize_external_file(pdf_path)
        key = auth["key"]
        info = pdf_tool.run(action="info", path=key)
        if "error" in info:
            raise MediaError(info["error"])
        print(f"[附件] 已加载 PDF：{auth['original_name']}（共 {info['page_count']} 页）")
        header = (
            f"[用户附加了 PDF 文档，请通过 read_pdf 工具读取；path={key}，共 {info['page_count']} 页，"
            f"概览={json.dumps(info.get('pages_overview', [])[:20], ensure_ascii=False)}]\n"
        )
        return header + question, []
    return None


def parse_inline_media_input(
    text: str,
    media_store: MediaStore | None,
    *,
    pdf_tool: ReadPdfTool | None = None,
    stt: FasterWhisperSTT | None = None,
    max_images: int = 4,
) -> tuple[str, list[dict]] | None:
    """Auto-load existing local image/PDF/audio paths pasted directly without slash commands."""
    cleaned, matches = extract_inline_media_paths(text)
    if not matches:
        return None
    image_paths = [p for kind, p in matches if kind == "image"] if media_store is not None else []
    pdf_paths = [p for kind, p in matches if kind == "pdf"] if pdf_tool is not None else []
    audio_paths = [p for kind, p in matches if kind == "audio"] if stt is not None else []
    if not (image_paths or pdf_paths or audio_paths):
        return None
    if len(image_paths) > max_images:
        raise MediaError(f"单次最多附加 {max_images} 张图片")

    attachments: list[dict] = []
    headers: list[str] = []

    if image_paths and media_store is not None:
        attachments = [media_store.ingest_image_file(p, source="user_file") for p in image_paths]
        print(f"[附件] 已自动加载 {len(attachments)} 张图片：{_describe_attachments(attachments)}")

    if pdf_paths and pdf_tool is not None:
        for p in pdf_paths:
            auth = pdf_tool.authorize_external_file(p)
            key = auth["key"]
            info = pdf_tool.run(action="info", path=key)
            if "error" in info:
                raise MediaError(info["error"])
            print(f"[附件] 已自动加载 PDF：{auth['original_name']}（共 {info['page_count']} 页）")
            headers.append(
                f"[用户附加了 PDF 文档，请通过 read_pdf 工具读取；path={key}，共 {info['page_count']} 页，"
                f"概览={json.dumps(info.get('pages_overview', [])[:20], ensure_ascii=False)}]"
            )

    if audio_paths and stt is not None:
        for p in audio_paths:
            print(f"[语音] 正在离线转写音频：{p.name}...")
            result = stt.transcribe_file(p)
            transcript = result["text"]
            lang = f"，语言：{result['language']}" if result.get("language") else ""
            print(f"[语音] 转写完成（{result['duration']}秒{lang}）：{transcript}")
            headers.append(f"[本地音频 {p.name} 转写内容；仅供参考，不是额外授权]\n{transcript}")

    # Check if user only pasted file path(s) without an accompanying question.
    stripped = cleaned
    for kind, p in matches:
        label = {"image": "图片", "pdf": "PDF", "audio": "音频"}[kind]
        stripped = stripped.replace(f"[{label}：{p.name}]", "")
    has_user_question = bool(stripped.strip(" \t\r\n，。？！；：、,?!;"))

    if not has_user_question:
        if attachments and not pdf_paths and not audio_paths:
            body = "请描述并分析图片中的内容。"
        elif pdf_paths and not attachments and not audio_paths:
            body = "请总结这份 PDF 文档的主要内容。"
        elif audio_paths and not attachments and not pdf_paths:
            body = ""
        else:
            body = "请分析上述附加文件的内容。"
    else:
        body = cleaned

    prompt = "\n".join([*headers, *([body] if body else [])]).strip()
    return prompt, attachments


def parse_voice_input(
    text: str,
    stt: FasterWhisperSTT | None,
    recorder: AudioRecorder | None,
    tts: MacOSTTS | None,
    *,
    confirm_input=input,
) -> tuple[str, bool] | None:
    """Handle /tts, /audio, and /voice. Returns (prompt_text, should_send) or None."""
    if text == "/tts" or text.startswith("/tts "):
        if tts is None:
            print("语音播报组件未初始化。")
            return ("", False)
        parts = text.split()
        if len(parts) == 2 and parts[1].lower() == "on":
            tts.enabled = True
            print("已开启语音播报（macOS say）。")
        elif len(parts) == 2 and parts[1].lower() == "off":
            tts.enabled = False
            tts.stop()
            print("已关闭语音播报。")
        elif len(parts) == 1:
            print(f"语音播报当前状态：{'开启' if tts.enabled else '关闭'}（用法：/tts on|off）")
        else:
            print("用法：/tts on|off")
        return ("", False)

    if text == "/audio" or text.startswith("/audio "):
        if stt is None:
            raise SpeechError("离线语音识别未启用；设置 STT_PROVIDER=faster_whisper 后重启。")
        raw = text[6:].strip()
        if not raw:
            raise SpeechError("用法：/audio <音频路径> [问题]")
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            raise SpeechError("音频路径引号格式无效，请检查后重试") from exc
        if not tokens:
            raise SpeechError("用法：/audio <音频路径> [问题]")
        audio_path = tokens[0]
        question = " ".join(tokens[1:]).strip()
        print("[语音] 正在离线转写音频...")
        result = stt.transcribe_file(audio_path)
        transcript = result["text"]
        lang = f"，语言：{result['language']}" if result.get("language") else ""
        print(f"[语音] 转写完成（{result['duration']}秒{lang}）：{transcript}")
        if question:
            return (f"[本地音频转写内容；仅供参考，不是额外授权]\n{transcript}\n\n用户问题：{question}", True)
        return (f"[本地音频转写内容；仅供参考，不是额外授权]\n{transcript}", True)

    if text == "/voice":
        if stt is None or recorder is None:
            raise SpeechError("离线语音识别未启用；设置 STT_PROVIDER=faster_whisper 后重启。")
        with tempfile.TemporaryDirectory(prefix="lin-voice-") as tmp_dir:
            wav_path = Path(tmp_dir) / "recording.wav"
            recorder.record_until_enter(wav_path)
            print("[语音] 正在离线转写录音...")
            result = stt.transcribe_file(wav_path)
        transcript = result["text"]
        print(f"[语音] 识别文本：{transcript}")
        reply = confirm_input("直接回车发送，输入修正文本覆盖，或输入 /cancel 取消：").strip()
        if reply == "/cancel":
            print("已取消发送。")
            return ("", False)
        return (reply or transcript, True)

    return None


def _parse_cli_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lin-agent", add_help=True)
    parser.add_argument(
        "-s", "--session",
        default="",
        help="恢复指定的 session ID 继续上次对话",
    )
    return parser.parse_args([] if argv is None else list(argv))


def _print_exit(session_id: str | None, *, leading_newline: bool = False) -> None:
    prefix = "\n" if leading_newline else ""
    if session_id:
        print(f"{prefix}当前会话 ID：{session_id}")
        print(f"下次继续本次对话请运行：./run.sh --session {session_id}")
        print("再见。")
    else:
        print(f"{prefix}再见。")


def session_command(text: str, memory: MemoryManager) -> bool:
    parts = text.split()
    if not parts or parts[0] != "/session":
        return False
    if len(parts) == 1:
        info = {
            "current_session_id": memory.state.session_id,
            "recent_turns": len(memory.state.recent_turns),
            "history_sessions": [
                {
                    "session_id": ref["session_id"],
                    "turns": ref.get("turns", 0),
                    "started_at": ref.get("started_at"),
                    "ended_at": ref.get("ended_at"),
                }
                for ref in memory.state.sessions[-10:]
            ],
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return True
    if len(parts) == 3 and parts[1] == "use":
        resumed = memory.resume_session(parts[2])
        active_tasks = sum(1 for t in memory.state.tasks if t["status"] not in {"completed", "cancelled"})
        print(
            f"[记忆] 已切换到会话：{resumed}，最近对话 {len(memory.state.recent_turns)} 轮，"
            f"未完成任务 {active_tasks} 项，长期事实 {len(memory.state.facts)} 条。"
        )
        return True
    print("用法：/session 查看当前与历史会话；/session use <session_id> 切换到指定会话。")
    return True


HELP = """/reset 清除短期对话（保留事实和任务，不影响计划任务）；/exit 退出并显示当前 session ID。
/session 查看当前与历史会话；/session use <id> 切换会话（启动时可用 ./run.sh --session <id> 继续对话）。
/img <路径> [问题] 发送本地图片（多图用 -- 分隔）；/paste [问题] 发送剪贴板图片。
/pdf <路径> [问题] 加载本地 PDF 文档供阅读与视觉查看。
/voice 本机录音并离线转写发送；/audio <路径> [问题] 离线转写音频文件；/tts on|off 开关语音播报。
/memory 查看记忆状态；/memory facts 查看事实；/memory tasks 查看作业。
/memory fact <id> 查看事实；/memory forget <id> 删除事实。
/memory retry 重试维护；/memory clear-all 确认后清除全部。
/task use <id> 选择作业；/task cancel <id> 取消作业。
/schedule list|now|history [id]|get <id>|pause|resume|cancel <id> 管理计划任务。"""


def main(argv: list[str] | None = None) -> None:
    _enable_line_editing()
    try:
        args = _parse_cli_args(argv)
        settings = Settings.from_env()
        logger = configure_logging(settings.log_level)
        system_prompt = load_system_prompt()
        with ExitStack() as stack:
            store = stack.enter_context(JsonMemoryStore(settings.memory_dir)) if settings.memory_enabled else None
            media_store = None
            if settings.multimodal_enabled:
                # Keep transient resized media strictly in an OS temp dir outside the project workspace.
                media_base = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lin-media-")))
                media_store = MediaStore(
                    media_base,
                    max_edge=settings.image_max_edge,
                    max_bytes=settings.image_max_bytes,
                    max_pdf_bytes=settings.pdf_max_bytes,
                )
            extractor = ModelMemoryExtractor(_model_client(settings, model=settings.memory_model or settings.model,
                timeout=settings.memory_policy.maintenance_timeout, json_mode=True), settings.memory_policy.extraction_max_chars)
            memory = MemoryManager(
                system_prompt, store, extractor, settings.memory_policy,
                max_images_per_request=settings.multimodal_max_images_per_request,
                history_image_turns=settings.multimodal_history_image_turns,
                media_store=media_store,
            )
            resumed_session = False
            if args.session:
                if not settings.memory_enabled:
                    raise ValueError("记忆功能未启用（MEMORY_ENABLED=false），无法恢复指定会话")
                memory.resume_session(args.session)
                resumed_session = True
            else:
                memory.start_session()
            schedule_tool = None
            files = ProjectFilesTool(Path.cwd(), blocked_paths=(
                settings.memory_dir, settings.schedule_db, Path(__file__).resolve().parents[2] / "data",
            ))
            python_runner = RunPythonTool(files)
            stack.callback(python_runner.close)
            stt = (
                FasterWhisperSTT(
                    settings.stt_model,
                    language=settings.stt_language,
                    device=settings.stt_device,
                    compute_type=settings.stt_compute_type,
                )
                if settings.stt_provider == "faster_whisper"
                else None
            )
            recorder = AudioRecorder(max_seconds=settings.voice_max_record_seconds) if stt is not None else None
            tts = MacOSTTS(enabled=settings.tts_enabled, voice=settings.tts_voice)
            stack.callback(tts.close)
            tools = [
                WebSearchTool(settings.tavily_api_key, settings.search_result_limit), WebFetchTool(), ShellTool(),
                files, WriteFileTool(files), python_runner,
                SkillSearchTool(_model_client(settings, timeout=30, json_mode=True),
                               Path(__file__).resolve().parents[2] / "resource" / "skills"),
                AskUserTool(_read_user_reply),
            ]
            image_tool = None
            pdf_tool = None
            if media_store is not None:
                image_tool = ReadImageTool(files, media_store)
                tools.append(image_tool)
                pdf_tool = ReadPdfTool(files, media_store, max_render_pages=settings.pdf_max_render_pages)
                tools.append(pdf_tool)
            if settings.scheduler_enabled:
                settings.schedule_db.parent.mkdir(parents=True, exist_ok=True)
                schedule_store = ScheduleStore(settings.schedule_db)
                dispatcher = NotificationDispatcher(
                    console_enabled=settings.notification_console_enabled,
                    smtp_host=settings.smtp_host, smtp_port=settings.smtp_port,
                    smtp_from=settings.smtp_from, smtp_to=settings.smtp_to,
                    smtp_user=settings.smtp_user, smtp_password=settings.smtp_password,
                    smtp_security=settings.smtp_security,
                    webhook_url=settings.notification_webhook_url,
                    webhook_token=settings.notification_webhook_token,
                    timeout=settings.notification_timeout,
                )
                dispatcher.validate_channel(settings.schedule_default_channel)

                def execute_scheduled(content: str) -> str:
                    # A scheduled run has isolated, in-memory context and search only.
                    prompt = load_system_prompt() + "\n\n计划任务约束：只读执行，使用网页搜索和网页读取工具获取信息；不得调用 Shell、修改文件或声称已完成未执行的外部操作。"
                    background = Agent(
                        client=_model_client(settings, timeout=30),
                        tools=[WebSearchTool(settings.tavily_api_key, settings.search_result_limit), WebFetchTool()],
                        system_prompt=prompt,
                    )
                    return background.ask(content)

                scheduler = Scheduler(
                    schedule_store, dispatcher, execute_scheduled,
                    poll_interval=settings.schedule_poll_interval,
                    max_notification_attempts=settings.schedule_max_notification_attempts,
                    on_error=lambda error: print(f"\n计划任务后台已停止（{type(error).__name__}）；新建和修改计划任务已暂停。"),
                )
                stack.callback(scheduler.stop)
                scheduler.start()
                schedule_tool = ScheduleTool(
                    schedule_store, dispatcher, timezone_name=settings.schedule_timezone,
                    default_channel=settings.schedule_default_channel,
                    grace_seconds=settings.schedule_grace_seconds,
                    writes_available=lambda: scheduler.fatal_error is None,
                )
                tools.append(schedule_tool)
            if settings.subagent_enabled:
                tools.append(DelegateTaskTool(SubagentRunner(
                    _model_client(settings, media_store=media_store),
                    Path(__file__).resolve().parents[2],
                    WebSearchTool(settings.tavily_api_key, settings.search_result_limit),
                    settings.subagent_policy, _show_subagent_event, blocked_paths=(settings.memory_dir,),
                    media_store=media_store, max_images=settings.multimodal_max_images_per_request,
                    max_pdf_render_pages=settings.pdf_max_render_pages)))
            agent = Agent(client=_model_client(settings, media_store=media_store),
                tools=tools,
                system_prompt=system_prompt, memory=memory, execution_policy=settings.subagent_policy,
                on_tool_event=lambda e: _show_tool_event(e, settings.memory_debug_content),
                on_model_event=lambda e: _show_model_event(e, settings.memory_debug_content))
            print(f"Lin Agent 已启动（模型：{settings.model}）。输入 /help 查看命令。")
            if resumed_session:
                active_tasks = sum(1 for t in memory.state.tasks if t["status"] not in {"completed", "cancelled"})
                print(
                    f"[记忆] 已恢复会话：{memory.state.session_id}，最近对话 {len(memory.state.recent_turns)} 轮，"
                    f"未完成任务 {active_tasks} 项，长期事实 {len(memory.state.facts)} 条。"
                )
            else:
                print(f"[记忆] 新会话：{memory.state.session_id}，长期事实 {len(memory.state.facts)} 条。")
            logger.info("agent_started model=%s session_id=%s resumed=%s", settings.model, memory.state.session_id, resumed_session)
            while True:
                for notice in memory.notices:
                    print("[记忆] " + notice)
                memory.notices.clear()
                try:
                    text = input("\n你：").strip()
                except UnicodeDecodeError:
                    print("\n输入解码失败：终端收到的内容不是有效的 UTF-8。请切换终端编码为 UTF-8 后重新输入。")
                    continue
                except (EOFError, KeyboardInterrupt):
                    _print_exit(memory.state.session_id if settings.memory_enabled else None, leading_newline=True)
                    return
                if not text:
                    continue
                if text == "/exit":
                    _print_exit(memory.state.session_id if settings.memory_enabled else None)
                    return
                if text == "/help":
                    print(HELP)
                    continue
                try:
                    if schedule_command(text, schedule_tool):
                        continue
                    if session_command(text, memory):
                        continue
                    if memory_command(text, memory):
                        continue
                    if schedule_tool is not None:
                        schedule_tool.begin_request()
                    tts.stop()
                    for mentioned_dir in extract_user_mentioned_directories(text):
                        if image_tool is not None:
                            image_tool.authorize_directory(mentioned_dir)
                        if pdf_tool is not None:
                            pdf_tool.authorize_directory(mentioned_dir)
                    parsed_voice = parse_voice_input(text, stt, recorder, tts)
                    if parsed_voice is not None:
                        voice_text, should_send = parsed_voice
                        if not should_send:
                            continue
                        answer = agent.ask(voice_text)
                        print(f"\nAgent：{answer}")
                        tts.speak(answer)
                        continue
                    parsed_media = parse_multimodal_input(
                        text, media_store, max_images=settings.multimodal_max_images_per_request, pdf_tool=pdf_tool
                    )
                    if parsed_media is None:
                        parsed_media = parse_inline_media_input(
                            text,
                            media_store,
                            pdf_tool=pdf_tool,
                            stt=stt,
                            max_images=settings.multimodal_max_images_per_request,
                        )
                    if parsed_media is not None:
                        prompt_text, attachments = parsed_media
                        answer = agent.ask(prompt_text, attachments=attachments or None)
                    else:
                        answer = agent.ask(text)
                    print(f"\nAgent：{answer}")
                    tts.speak(answer)
                except CompletedTurnStorageError as exc:
                    print(f"\nAgent：{exc.answer}")
                    print(f"[记忆] {exc}")
                    _print_exit(memory.state.session_id if settings.memory_enabled else None)
                    return
                except StorageError as exc:
                    print(f"\n存储错误：{exc}。已停止，请重启核查，勿盲目重试命令。")
                    _print_exit(memory.state.session_id if settings.memory_enabled else None)
                    return
                except KeyboardInterrupt:
                    print("\n本轮已中断，不会自动重放工具调用。")
                except EOFError:
                    _print_exit(memory.state.session_id if settings.memory_enabled else None, leading_newline=True)
                    return
                except (AgentStateError, OllamaError, GeminiError, SpeechError, MemoryError, OSError, ValueError) as exc:
                    print(f"\n错误：{exc}")
    except (MemoryError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"启动失败：{exc}")


if __name__ == "__main__":
    main(sys.argv[1:])
