from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..domain.delegation import SubagentPolicy
from ..domain.memory import MemoryPolicy


def _load_dotenv(path: str = ".env") -> None:
    """Load a small .env file without making a runtime dependency mandatory."""
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        return

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    model: str
    tavily_api_key: str | None
    search_result_limit: int
    log_level: str
    memory_enabled: bool = True
    memory_dir: Path = Path(__file__).resolve().parents[2] / "memory"
    memory_model: str = ""
    memory_debug_content: bool = False
    memory_policy: MemoryPolicy = field(default_factory=MemoryPolicy)
    scheduler_enabled: bool = False
    schedule_db: Path = Path(__file__).resolve().parents[2] / "data" / "schedules.sqlite3"
    schedule_timezone: str = "Asia/Tokyo"
    schedule_default_channel: str = "console"
    schedule_poll_interval: float = 1.0
    schedule_grace_seconds: int = 300
    schedule_max_notification_attempts: int = 5
    notification_console_enabled: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_from: str = ""
    smtp_to: str = ""
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_security: str = "starttls"
    notification_webhook_url: str = ""
    notification_webhook_token: str = ""
    notification_timeout: float = 15.0
    subagent_enabled: bool = True
    subagent_policy: SubagentPolicy = field(default_factory=SubagentPolicy)
    model_provider: str = "ollama"
    gemini_api_key: str = field(default="", repr=False)
    ollama_api_key: str = field(default="", repr=False)
    ollama_verify_ssl: bool = True
    ollama_num_ctx: int | None = None
    ollama_num_predict: int | None = None
    ollama_think: bool | None = None
    ollama_timeout: int = 600
    multimodal_enabled: bool = True
    image_max_edge: int = 1536
    image_max_bytes: int = 10_485_760
    multimodal_max_images_per_request: int = 4
    multimodal_history_image_turns: int = 1
    pdf_max_bytes: int = 20_971_520
    pdf_max_render_pages: int = 3
    stt_provider: str = "faster_whisper"
    stt_model: str = "base"
    stt_language: str = ""
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    voice_max_record_seconds: int = 120
    tts_enabled: bool = False
    tts_voice: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        root = Path(__file__).resolve().parents[2]
        provider = os.getenv("MODEL_PROVIDER", "ollama").strip().lower()
        if provider not in {"ollama", "gemini"}:
            raise ValueError("MODEL_PROVIDER 必须为 ollama 或 gemini")
        return cls(
            ollama_host=os.getenv("OLLAMA_HOST", "http://192.168.3.120:11434").rstrip("/"),
            model=(os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") if provider == "gemini"
                   else os.getenv("OLLAMA_MODEL", "huihui-ai_Huihui-Qwen3-4B-abliterated-v2-GGUF:Q4_K_M")),
            model_provider=provider,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            ollama_api_key=os.getenv("OLLAMA_API_KEY", "").strip(),
            ollama_verify_ssl=_boolean("OLLAMA_VERIFY_SSL", True),
            ollama_num_ctx=_optional_positive_int("OLLAMA_NUM_CTX"),
            ollama_num_predict=_optional_positive_int("OLLAMA_NUM_PREDICT"),
            ollama_think=_optional_boolean("OLLAMA_THINK"),
            ollama_timeout=_bounded_int("OLLAMA_TIMEOUT", 600, 1, 3600),
            multimodal_enabled=_boolean("MULTIMODAL_ENABLED", True),
            image_max_edge=_bounded_int("IMAGE_MAX_EDGE", 1536, 256, 4096),
            image_max_bytes=_bounded_int("IMAGE_MAX_BYTES", 10_485_760, 65_536, 52_428_800),
            multimodal_max_images_per_request=_bounded_int("MULTIMODAL_MAX_IMAGES_PER_REQUEST", 4, 1, 16),
            multimodal_history_image_turns=_bounded_int("MULTIMODAL_HISTORY_IMAGE_TURNS", 1, 0, 10),
            pdf_max_bytes=_bounded_int("PDF_MAX_BYTES", 20_971_520, 65_536, 104_857_600),
            pdf_max_render_pages=_bounded_int("PDF_MAX_RENDER_PAGES", 3, 1, 10),
            stt_provider=_stt_provider("STT_PROVIDER", "faster_whisper"),
            stt_model=os.getenv("STT_MODEL", "base").strip() or "base",
            stt_language=os.getenv("STT_LANGUAGE", "").strip(),
            stt_device=os.getenv("STT_DEVICE", "cpu").strip() or "cpu",
            stt_compute_type=os.getenv("STT_COMPUTE_TYPE", "int8").strip() or "int8",
            voice_max_record_seconds=_bounded_int("VOICE_MAX_RECORD_SECONDS", 120, 3, 600),
            tts_enabled=_boolean("TTS_ENABLED", False),
            tts_voice=os.getenv("TTS_VOICE", "").strip(),
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            search_result_limit=int(os.getenv("SEARCH_RESULT_LIMIT", "5")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            subagent_enabled=_boolean("SUBAGENT_ENABLED", True),
            subagent_policy=SubagentPolicy(
                max_tasks=_bounded_int("SUBAGENT_MAX_TASKS", 2, 1, 8),
                max_rounds=_bounded_int("SUBAGENT_MAX_ROUNDS", 5, 1, 6),
                max_calls=_bounded_int("AGENT_MAX_MODEL_CALLS", 18, 2, 100),
                timeout=_bounded_float("SUBAGENT_TIMEOUT", 120, 0.01, 600),
                input_chars=_bounded_int("SUBAGENT_INPUT_CHARS", 24000, 1000, 100000),
                context_chars=_bounded_int("SUBAGENT_CONTEXT_CHARS", 48000, 1000, 200000),
                result_chars=_bounded_int("SUBAGENT_RESULT_CHARS", 3000, 1000, 4000),
            ),
            memory_enabled=_boolean("MEMORY_ENABLED", True),
            memory_dir=_memory_directory(),
            memory_model=os.getenv("MEMORY_MODEL", ""),
            memory_debug_content=_boolean("MEMORY_DEBUG_CONTENT", False),
            memory_policy=MemoryPolicy(**{
                name: int(os.getenv("MEMORY_" + name.upper(), str(default)))
                for name, default in (("recent_turns", 10), ("context_max_chars", 48000),
                    ("facts_max_chars", 8000), ("tasks_max_chars", 6000),
                    ("tool_context_max_chars", 4000), ("extraction_max_chars", 24000),
                    ("maintenance_calls", 2), ("maintenance_timeout", 30),
                    ("backlog_warning_turns", 30))
            }),
            scheduler_enabled=_boolean("SCHEDULER_ENABLED", True),
            schedule_db=_path_from_root("SCHEDULE_DB", "data/schedules.sqlite3", root),
            schedule_timezone=_timezone("SCHEDULE_TIMEZONE", "Asia/Tokyo"),
            schedule_default_channel=_nonempty("SCHEDULE_DEFAULT_CHANNEL", "console"),
            schedule_poll_interval=_positive_float("SCHEDULE_POLL_INTERVAL", 1.0),
            schedule_grace_seconds=_bounded_int("SCHEDULE_GRACE_SECONDS", 300, 0, 31_536_000),
            schedule_max_notification_attempts=_positive_int("SCHEDULE_MAX_NOTIFICATION_ATTEMPTS", 5),
            notification_console_enabled=_boolean("NOTIFICATION_CONSOLE_ENABLED", True),
            smtp_host=os.getenv("SMTP_HOST", ""),
            smtp_port=_bounded_int("SMTP_PORT", 587, 1, 65535),
            smtp_from=os.getenv("SMTP_FROM", ""),
            smtp_to=os.getenv("SMTP_TO", ""),
            smtp_user=os.getenv("SMTP_USER", ""),
            smtp_password=os.getenv("SMTP_PASSWORD", ""),
            smtp_security=os.getenv("SMTP_SECURITY", "starttls"),
            notification_webhook_url=os.getenv("NOTIFICATION_WEBHOOK_URL", ""),
            notification_webhook_token=os.getenv("NOTIFICATION_WEBHOOK_TOKEN", ""),
            notification_timeout=_bounded_float("NOTIFICATION_TIMEOUT", 15.0, 0.01, 300),
        )


def _boolean(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name}必须是true或false")
    return value in {"true", "1"}


def _optional_boolean(name: str) -> bool | None:
    raw = os.getenv(name, "").strip().lower()
    if not raw or raw == "auto":
        return None
    if raw not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name}必须是true、false或auto")
    return raw in {"true", "1"}


def _memory_directory() -> Path:
    root = Path(__file__).resolve().parents[2]
    configured = Path(os.getenv("MEMORY_DIR", "memory")).expanduser()
    return (configured if configured.is_absolute() else root / configured).resolve()


def _path_from_root(name: str, default: str, root: Path) -> Path:
    configured = Path(os.getenv(name, default)).expanduser()
    return (configured if configured.is_absolute() else root / configured).resolve()


def _positive_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name}必须是正数") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}必须是正数")
    return value


def _positive_int(name: str, default: int, allow_zero: bool = False) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name}必须是{'非负' if allow_zero else '正'}整数") from exc
    if value < (0 if allow_zero else 1):
        raise ValueError(f"{name}必须是{'非负' if allow_zero else '正'}整数")
    return value


def _optional_positive_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}必须是正整数") from exc
    if value < 1:
        raise ValueError(f"{name}必须是正整数")
    return value


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = _positive_int(name, default, allow_zero=minimum == 0)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name}必须在{minimum}到{maximum}之间")
    return value


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    value = _positive_float(name, default)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name}必须在{minimum}到{maximum}之间")
    return value


def _timezone(name: str, default: str) -> str:
    value = os.getenv(name, default)
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"{name}必须是有效的IANA时区") from exc
    return value


def _nonempty(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    if not value:
        raise ValueError(f"{name}不能为空")
    return value


def _stt_provider(name: str, default: str) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in {"faster_whisper", "none"}:
        raise ValueError(f"{name}必须为 faster_whisper 或 none")
    return value
