"""Offline speech-to-text (faster-whisper + ffmpeg) and optional macOS TTS (say)."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable


class SpeechError(RuntimeError):
    """User-facing error for offline speech recording, transcription, or playback."""


SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".aiff", ".aif",
}


def clean_for_speech(text: str, max_chars: int = 2000) -> str:
    """Strip markdown syntax and long URLs so spoken answers sound natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " 代码块略。", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[#*_~>|]+", " ", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "……"
    return cleaned


def _convert_to_wav(source: Path, dest: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SpeechError("未找到 ffmpeg，无法转换音频格式")
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(source), "-ac", "1", "-ar", "16000", "-f", "wav", str(dest)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        raise SpeechError("音频格式转换失败，请确认文件未损坏")
    return dest


class FasterWhisperSTT:
    """Lazy-loaded offline Whisper transcriber backed by faster-whisper."""

    def __init__(
        self,
        model_size: str = "base",
        *,
        language: str = "",
        device: str = "cpu",
        compute_type: str = "int8",
        max_audio_bytes: int = 52_428_800,
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.max_audio_bytes = max_audio_bytes
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechError("未安装 faster-whisper，无法使用离线语音识别。请运行 pip install faster-whisper。") from exc
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:
            raise SpeechError(
                f"离线语音模型加载失败（{self.model_size}）：{type(exc).__name__}。"
                "首次使用需联网下载模型，或将 STT_MODEL 设为本机已下载模型目录。"
            ) from exc
        return self._model

    def transcribe_file(self, path: str | Path) -> dict[str, Any]:
        candidate = Path(path).expanduser()
        if not candidate.exists():
            raise SpeechError(f"音频文件不存在：{path}")
        if not candidate.is_file():
            raise SpeechError(f"目标不是普通文件：{path}")
        size = candidate.stat().st_size
        if size <= 0:
            raise SpeechError(f"音频文件为空：{path}")
        if size > self.max_audio_bytes:
            raise SpeechError(f"音频超过大小限制（最大 {self.max_audio_bytes // (1024 * 1024)} MB）")
        if candidate.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise SpeechError("不支持的音频格式，支持 wav/mp3/m4a/ogg/flac/aac/webm/aiff")

        model = self._load_model()
        with tempfile.TemporaryDirectory(prefix="lin-stt-") as tmp_dir:
            target = candidate
            if candidate.suffix.lower() != ".wav" and shutil.which("ffmpeg"):
                target = _convert_to_wav(candidate, Path(tmp_dir) / "input.wav")
            try:
                segments, info = model.transcribe(
                    str(target),
                    language=self.language or None,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()
            except Exception as exc:
                raise SpeechError(f"离线语音识别失败：{type(exc).__name__}") from exc

        if not text:
            raise SpeechError("未识别到有效语音内容，请重试")
        return {
            "text": text,
            "language": str(getattr(info, "language", "") or ""),
            "duration": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
        }


class AudioRecorder:
    """Bounded microphone recorder using ffmpeg on macOS."""

    def __init__(self, *, max_seconds: int = 120, input_device: str = ":0") -> None:
        self.max_seconds = max(3, max_seconds)
        self.input_device = input_device

    def record_until_enter(
        self,
        output_wav: Path,
        *,
        wait_stop: Callable[[], None] | None = None,
    ) -> Path:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise SpeechError("未找到 ffmpeg，无法录音。请先安装 ffmpeg 或使用 /audio <文件路径>。")
        if sys.platform != "darwin":
            raise SpeechError("当前仅内置 macOS 麦克风录音，其他平台请使用 /audio <文件路径>。")

        cmd = [
            ffmpeg, "-y", "-nostats", "-loglevel", "error",
            "-f", "avfoundation", "-i", self.input_device,
            "-ac", "1", "-ar", "16000", "-t", str(self.max_seconds),
            str(output_wav),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            if wait_stop is not None:
                wait_stop()
            else:
                input(f"正在录音（最长 {self.max_seconds} 秒），按回车结束...")
        finally:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGINT)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)

        if not output_wav.is_file() or output_wav.stat().st_size <= 44:
            raise SpeechError("未录到有效音频，请检查系统麦克风权限与输入设备。")
        return output_wav


class MacOSTTS:
    """Non-blocking macOS speech output via /usr/bin/say with safe cleanup."""

    def __init__(self, *, enabled: bool = False, voice: str = "") -> None:
        self.enabled = enabled
        self.voice = voice.strip()
        self._process: subprocess.Popen | None = None

    def speak(self, text: str) -> None:
        if not self.enabled:
            return
        spoken = clean_for_speech(text)
        if not spoken:
            return
        say_bin = shutil.which("say")
        if not say_bin:
            return
        self.stop()
        cmd = [say_bin]
        if self.voice:
            cmd.extend(["-v", self.voice])
        cmd.append(spoken)
        try:
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._process = None

    def stop(self) -> None:
        proc = self._process
        self._process = None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=2)
            except OSError:
                pass

    def close(self) -> None:
        self.stop()
