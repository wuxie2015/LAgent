"""Bounded local media validation, preprocessing, storage, and base64 loading."""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import io
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from uuid import uuid4

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
except ImportError:  # pragma: no cover - optional fallback when Pillow is absent
    Image = None
    ImageOps = None
    UnidentifiedImageError = OSError


class MediaError(ValueError):
    """User-facing error for invalid, unsupported, or oversized media input."""


_MAGIC_TYPES: tuple[tuple[bytes, str, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"GIF87a", "image/gif", ".gif"),
    (b"GIF89a", "image/gif", ".gif"),
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
PDF_EXTENSIONS = {".pdf"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".aiff", ".aif"}
_TRAILING_PUNCT = "，。？！；：、,?!;)]}》」】"


def _scan_tokens(text: str) -> list[tuple[int, int, str]]:
    """Scan text into (start, end, unescaped_value) tokens, supporting quotes and backslash escapes."""
    tokens: list[tuple[int, int, str]] = []
    n = len(text)
    i = 0
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        ch = text[i]
        if ch in {"'", '"'}:
            quote = ch
            i += 1
            chars: list[str] = []
            while i < n and text[i] != quote:
                if quote == '"' and text[i] == "\\" and i + 1 < n and text[i + 1] in {'"', "\\"}:
                    chars.append(text[i + 1])
                    i += 2
                else:
                    chars.append(text[i])
                    i += 1
            if i < n and text[i] == quote:
                i += 1
            tokens.append((start, i, "".join(chars)))
        else:
            chars = []
            while i < n and not text[i].isspace():
                if text[i] == "\\" and i + 1 < n:
                    chars.append(text[i + 1])
                    i += 2
                else:
                    chars.append(text[i])
                    i += 1
            tokens.append((start, i, "".join(chars)))
    return tokens


def _classify_existing_media_path(raw: str) -> tuple[str, Path, str] | None:
    """Return (kind, resolved_path, trailing_punct) if raw points to an existing local media file."""
    if not raw or "://" in raw or not (raw.startswith("/") or raw.startswith("~/")):
        return None
    candidate = raw
    trailing = ""
    while candidate:
        suffix = Path(candidate).suffix.lower()
        kind = (
            "image" if suffix in IMAGE_EXTENSIONS
            else "pdf" if suffix in PDF_EXTENSIONS
            else "audio" if suffix in AUDIO_EXTENSIONS
            else None
        )
        if kind is not None:
            try:
                expanded = Path(candidate).expanduser()
                if expanded.is_file():
                    return kind, expanded.resolve(), trailing
            except OSError:
                pass
        if candidate[-1] in _TRAILING_PUNCT:
            trailing = candidate[-1] + trailing
            candidate = candidate[:-1]
        else:
            break
    return None


def extract_inline_media_paths(text: str) -> tuple[str, list[tuple[str, Path]]]:
    """Detect existing local image/PDF/audio paths pasted directly in user input."""
    tokens = _scan_tokens(text)
    matches: list[tuple[str, Path]] = []
    replacements: list[tuple[int, int, str]] = []
    labels = {"image": "图片", "pdf": "PDF", "audio": "音频"}
    for start, end, value in tokens:
        found = _classify_existing_media_path(value)
        if found is None:
            continue
        kind, resolved, trailing = found
        matches.append((kind, resolved))
        replacements.append((start, end, f"[{labels[kind]}：{resolved.name}]{trailing}"))
    if not matches:
        return text, []
    pieces: list[str] = []
    cursor = 0
    for start, end, repl in replacements:
        pieces.append(text[cursor:start])
        pieces.append(repl)
        cursor = end
    pieces.append(text[cursor:])
    cleaned = "".join(pieces).strip()
    return cleaned, matches


_SENSITIVE_DIR_NAMES = {".ssh", ".aws", ".gnupg", ".git", "memory"}
_SENSITIVE_FILE_PATTERNS = ("*.pem", "*.key", "*credentials*", "*secret*", "*.sqlite*")


def _is_sensitive_path(parts: tuple[str, ...]) -> bool:
    for raw_part in parts:
        part = raw_part.casefold()
        if part in _SENSITIVE_DIR_NAMES or part.startswith(".env"):
            return True
        if any(fnmatch.fnmatch(part, pat) for pat in _SENSITIVE_FILE_PATTERNS):
            return True
    return False


def extract_user_mentioned_directories(text: str) -> list[Path]:
    """Return existing local directories explicitly mentioned by the user (excluding / and ~)."""
    home = Path.home().resolve()
    found: list[Path] = []
    seen: set[Path] = set()
    for _, _, raw in _scan_tokens(text):
        if not raw or "://" in raw or not (raw.startswith("/") or raw.startswith("~/")):
            continue
        candidate_str = raw
        while candidate_str:
            try:
                expanded = Path(candidate_str).expanduser()
                if expanded.is_dir():
                    resolved = expanded.resolve()
                    if (
                        resolved != resolved.parent
                        and resolved != home
                        and not _is_sensitive_path(resolved.parts)
                        and resolved not in seen
                    ):
                        seen.add(resolved)
                        found.append(resolved)
                    break
            except OSError:
                pass
            if candidate_str[-1] in _TRAILING_PUNCT:
                candidate_str = candidate_str[:-1]
            else:
                break
    return found


def read_authorized_external_file(
    raw_path: str,
    authorized_dirs: list[Path],
    *,
    max_bytes: int,
    blocked_paths: tuple[Path, ...] = (),
) -> tuple[bytes, Path] | None:
    """Safely read an absolute file path inside a user-authorized external directory (no copying)."""
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        return None
    try:
        resolved = candidate.resolve()
    except RuntimeError as exc:
        raise MediaError("路径包含循环符号链接") from exc

    matched_root = next((root for root in authorized_dirs if resolved.is_relative_to(root)), None)
    if matched_root is None:
        return None

    folded_resolved = Path(str(resolved).casefold())
    for blocked in blocked_paths:
        if folded_resolved.is_relative_to(Path(str(blocked).casefold())):
            raise MediaError("禁止访问此运行时路径")

    relative = resolved.relative_to(matched_root)
    if _is_sensitive_path(relative.parts):
        raise MediaError("禁止读取敏感或内部路径")

    dir_fd = os.open(matched_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parent.parts:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        fd = os.open(relative.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=dir_fd)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise MediaError("目标不是普通文件")
            if info.st_size <= 0:
                raise MediaError("文件为空")
            if info.st_size > max_bytes:
                raise MediaError(f"文件超过大小限制（最大 {max_bytes // (1024 * 1024)} MB）")
            data = stream.read(max_bytes + 1)
    finally:
        os.close(dir_fd)

    if len(data) > max_bytes:
        raise MediaError(f"文件超过大小限制（最大 {max_bytes // (1024 * 1024)} MB）")
    return data, resolved


def _sniff_image(data: bytes) -> tuple[str, str]:
    for signature, mime, ext in _MAGIC_TYPES:
        if data.startswith(signature):
            return mime, ext
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise MediaError("不支持的图片格式，仅支持 PNG、JPEG、WEBP 或 GIF")


def _safe_name(name: str, fallback: str = "image") -> str:
    cleaned = Path(name or fallback).name.strip()
    return (cleaned or fallback)[:200]


class MediaStore:
    """Stores preprocessed media attachments under a private controlled directory."""

    def __init__(
        self,
        base_dir: Path,
        *,
        max_edge: int = 1536,
        max_bytes: int = 10_485_760,
        max_pdf_bytes: int = 20_971_520,
    ) -> None:
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.max_edge = max_edge
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes

    @property
    def attachments_dir(self) -> Path:
        return self.base_dir / "attachments"

    def _ensure_dir(self, path: Path) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.base_dir, 0o700)
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path, 0o700)

    def resolve(self, ref: dict) -> Path:
        relative = ref.get("path") if isinstance(ref, dict) else None
        if not isinstance(relative, str) or not relative:
            raise MediaError("附件路径缺失")
        rel_path = Path(relative)
        if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts or rel_path.parts[0] != "attachments":
            raise MediaError("附件路径越界")
        current = self.base_dir
        for part in rel_path.parts:
            current = current / part
            if current.is_symlink():
                raise MediaError("附件目录内不允许符号链接")
        resolved = current.resolve()
        if not resolved.is_relative_to(self.attachments_dir):
            raise MediaError("附件路径越界")
        return resolved

    def exists(self, ref: dict) -> bool:
        try:
            path = self.resolve(ref)
        except MediaError:
            return False
        return path.is_file()

    def _write_bytes(self, relative_dir: str, filename: str, data: bytes) -> str:
        target_dir = self.base_dir / relative_dir
        self._ensure_dir(target_dir)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target_dir, prefix=".att-tmp-", delete=False) as stream:
                tmp_path = Path(stream.name)
                os.chmod(tmp_path, 0o600)
                stream.write(data)
                stream.flush()
            final_path = target_dir / filename
            os.replace(tmp_path, final_path)
            os.chmod(final_path, 0o600)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return f"{relative_dir}/{filename}"

    def ingest_image_bytes(
        self,
        data: bytes,
        *,
        source: str,
        original_name: str = "image.png",
        page: int | None = None,
    ) -> dict:
        if not data:
            raise MediaError("图片内容为空")
        if len(data) > self.max_bytes:
            raise MediaError(f"图片超过大小限制（最大 {self.max_bytes // (1024 * 1024)} MB）")
        mime_type, ext = _sniff_image(data)
        encoded = data
        width: int | None = None
        height: int | None = None
        if Image is not None:
            try:
                with Image.open(io.BytesIO(data)) as raw_img:
                    if raw_img.format not in {"PNG", "JPEG", "WEBP", "GIF"}:
                        raise MediaError("不支持的图片格式，仅支持 PNG、JPEG、WEBP 或 GIF")
                    img = ImageOps.exif_transpose(raw_img)
                    if max(img.size) > self.max_edge:
                        img.thumbnail((self.max_edge, self.max_edge))
                    width, height = img.size
                    has_alpha = img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info)
                    buf = io.BytesIO()
                    if has_alpha:
                        if img.mode != "RGBA":
                            img = img.convert("RGBA")
                        img.save(buf, format="PNG", optimize=True)
                        mime_type, ext = "image/png", ".png"
                    else:
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        img.save(buf, format="JPEG", quality=85, optimize=True)
                        mime_type, ext = "image/jpeg", ".jpg"
                    encoded = buf.getvalue()
            except MediaError:
                raise
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise MediaError("无法解析图片文件，请确认文件未损坏") from exc

        att_id = f"att_{uuid4().hex}"
        rel_path = self._write_bytes("attachments", f"{att_id}{ext}", encoded)
        ref: dict = {
            "id": att_id,
            "kind": "image",
            "mime_type": mime_type,
            "path": rel_path,
            "source": source,
            "original_name": _safe_name(original_name, "image" + ext),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "size_bytes": len(encoded),
        }
        if width is not None and height is not None:
            ref["width"] = width
            ref["height"] = height
        if page is not None:
            ref["page"] = page
        return ref

    def ingest_image_file(self, path: str | Path, *, source: str = "user_file") -> dict:
        candidate = Path(path).expanduser()
        if not candidate.exists():
            raise MediaError(f"图片文件不存在：{path}")
        if not candidate.is_file():
            raise MediaError(f"目标不是普通文件：{path}")
        size = candidate.stat().st_size
        if size <= 0:
            raise MediaError(f"图片文件为空：{path}")
        if size > self.max_bytes:
            raise MediaError(f"图片超过大小限制（最大 {self.max_bytes // (1024 * 1024)} MB）")
        data = candidate.read_bytes()
        return self.ingest_image_bytes(data, source=source, original_name=candidate.name)

    def ingest_pdf_file(self, path: str | Path, *, source: str = "user_pdf") -> dict:
        candidate = Path(path).expanduser()
        if not candidate.exists():
            raise MediaError(f"PDF 文件不存在：{path}")
        if not candidate.is_file():
            raise MediaError(f"目标不是普通文件：{path}")
        size = candidate.stat().st_size
        if size <= 0:
            raise MediaError(f"PDF 文件为空：{path}")
        if size > self.max_pdf_bytes:
            raise MediaError(f"PDF 超过大小限制（最大 {self.max_pdf_bytes // (1024 * 1024)} MB）")
        data = candidate.read_bytes()
        if not data.startswith(b"%PDF-"):
            raise MediaError("文件不是有效的 PDF 文档")
        att_id = f"pdf_{uuid4().hex}"
        rel_path = self._write_bytes("attachments/pdfs", f"{att_id}.pdf", data)
        return {
            "id": att_id,
            "kind": "pdf",
            "mime_type": "application/pdf",
            "path": rel_path,
            "source": source,
            "original_name": _safe_name(candidate.name, "document.pdf"),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }

    def load_base64(self, ref: dict) -> tuple[str, str]:
        path = self.resolve(ref)
        if not path.is_file():
            raise MediaError(f"附件文件不存在：{ref.get('original_name', ref.get('id', 'unknown'))}")
        data = path.read_bytes()
        mime_type = str(ref.get("mime_type") or "application/octet-stream")
        return mime_type, base64.b64encode(data).decode("ascii")


def capture_clipboard_image(store: MediaStore) -> dict:
    """Capture an image from the system clipboard on macOS into MediaStore."""
    with tempfile.TemporaryDirectory(prefix="lin-clip-") as tmp_dir:
        tmp_png = Path(tmp_dir) / "clipboard.png"
        pngpaste = shutil.which("pngpaste")
        if pngpaste:
            proc = subprocess.run([pngpaste, str(tmp_png)], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and tmp_png.is_file() and tmp_png.stat().st_size > 0:
                return store.ingest_image_bytes(
                    tmp_png.read_bytes(), source="clipboard", original_name="clipboard.png"
                )
        if sys.platform != "darwin":
            raise MediaError("当前平台未安装剪贴板图片工具（请使用 /img <文件路径>）")

        osascript = shutil.which("osascript")
        if not osascript:
            raise MediaError("未找到 osascript，无法读取系统剪贴板图片")

        # Try PNG first, then fall back to TIFF (common for macOS screenshot/browser copies).
        for clip_class, ext in (("«class PNGf»", ".png"), ("TIFF picture", ".tiff")):
            out_file = Path(tmp_dir) / f"clip{ext}"
            script = (
                f'set outFile to POSIX file "{out_file}"\n'
                f'set rawData to the clipboard as {clip_class}\n'
                f'set fp to open for access outFile with write permission\n'
                f'set eof fp to 0\n'
                f'write rawData to fp\n'
                f'close access fp\n'
            )
            proc = subprocess.run([osascript, "-e", script], capture_output=True, text=True, timeout=10)
            if proc.returncode != 0 or not out_file.is_file() or out_file.stat().st_size == 0:
                continue
            raw = out_file.read_bytes()
            if ext == ".tiff":
                if Image is None:
                    raise MediaError("剪贴板为 TIFF 图片，需要安装 Pillow 才能转换")
                try:
                    with Image.open(io.BytesIO(raw)) as img:
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        raw = buf.getvalue()
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    raise MediaError("剪贴板图片解码失败") from exc
            return store.ingest_image_bytes(raw, source="clipboard", original_name="clipboard.png")

    raise MediaError("剪贴板中没有检测到图片，请先截图或复制图片后再试")
