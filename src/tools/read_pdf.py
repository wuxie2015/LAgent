"""Bounded read-only PDF tool: metadata/TOC, paged text extraction, and visual page rendering."""
from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import Any
from uuid import uuid4

from ..common.media import MediaError, MediaStore, read_authorized_external_file
from ..common.tool_errors import tool_error
from ..domain.memory.privacy import redact
from .read_only import ProjectFilesTool

try:
    import pymupdf
except ImportError:  # pragma: no cover - optional fallback when PyMuPDF is absent
    pymupdf = None


class ReadPdfTool:
    name = "read_pdf"
    max_text_pages = 10
    max_text_chars = 16000

    definition = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "只读 PDF 文档：action=info 查看页数、目录和每页文本/图像概览；"
                "action=text 分页抽取纯文本（单次最多10页）；"
                "action=render 将指定页渲染为图片送入视觉上下文（适合扫描件、图表、公式页）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["info", "text", "render"]},
                    "path": {
                        "type": "string",
                        "description": "工作区相对 PDF 路径、用户明确提供的外部目录内绝对路径，或 /pdf 提供的附件标识",
                    },
                    "start_page": {"type": "integer", "minimum": 1, "description": "起始页码（从 1 开始）"},
                    "end_page": {"type": "integer", "minimum": 1, "description": "结束页码（包含）"},
                    "dpi": {"type": "integer", "minimum": 72, "maximum": 200, "description": "render 渲染分辨率，默认 150"},
                },
                "required": ["action", "path"],
            },
        },
    }

    def __init__(
        self,
        files: ProjectFilesTool,
        media_store: MediaStore,
        *,
        max_render_pages: int = 3,
    ) -> None:
        self.files = files
        self.media_store = media_store
        self.max_render_pages = max(1, max_render_pages)
        self._authorized: dict[str, tuple[Path, str]] = {}
        self._authorized_dirs: list[Path] = []

    def authorize_directory(self, directory: str | Path) -> None:
        resolved = Path(directory).expanduser().resolve()
        if resolved.is_dir() and resolved not in self._authorized_dirs:
            self._authorized_dirs.append(resolved)

    def authorize_ref(self, ref: dict[str, Any]) -> str:
        """Allow this session's tool to read a user-ingested PDF inside MediaStore."""
        resolved = self.media_store.resolve(ref)
        key = str(ref["path"])
        display = str(ref.get("original_name") or resolved.name)
        self._authorized[key] = (resolved, display)
        if isinstance(ref.get("id"), str):
            self._authorized[ref["id"]] = (resolved, display)
        return key

    def authorize_external_file(self, path: str | Path) -> dict[str, Any]:
        """Authorize reading an explicit user-supplied PDF in place without copying it."""
        candidate = Path(path).expanduser()
        if not candidate.exists():
            raise MediaError(f"PDF 文件不存在：{path}")
        if not candidate.is_file():
            raise MediaError(f"目标不是普通文件：{path}")
        resolved = candidate.resolve()
        size = resolved.stat().st_size
        if size <= 0:
            raise MediaError(f"PDF 文件为空：{path}")
        if size > self.media_store.max_pdf_bytes:
            raise MediaError(f"PDF 超过大小限制（最大 {self.media_store.max_pdf_bytes // (1024 * 1024)} MB）")
        with resolved.open("rb") as stream:
            header = stream.read(5)
        if header != b"%PDF-":
            raise MediaError("文件不是有效的 PDF 文档")
        pdf_id = f"pdf_{uuid4().hex}"
        key = f"pdf_ref:{pdf_id}"
        self._authorized[key] = (resolved, resolved.name)
        return {
            "id": pdf_id,
            "key": key,
            "original_name": resolved.name,
            "size_bytes": size,
        }

    def _read_pdf_bytes(self, path: str) -> tuple[bytes, str, str]:
        if path in self._authorized:
            resolved, display = self._authorized[path]
            if not resolved.is_file():
                raise FileNotFoundError(path)
            size = resolved.stat().st_size
            if size <= 0 or size > self.media_store.max_pdf_bytes:
                raise MediaError(f"PDF 超过大小限制（最大 {self.media_store.max_pdf_bytes // (1024 * 1024)} MB）")
            data = resolved.read_bytes()
            return data, path, display

        external = read_authorized_external_file(
            path,
            self._authorized_dirs,
            max_bytes=self.media_store.max_pdf_bytes,
            blocked_paths=self.files.blocked_paths,
        )
        if external is not None:
            data, resolved_ext = external
            if not data.startswith(b"%PDF-"):
                raise MediaError("文件不是有效的 PDF 文档")
            return data, str(resolved_ext), resolved_ext.name

        resolved = self.files._path(path)
        relative = resolved.relative_to(self.files.root)
        with self.files._directory(relative.parent.parts) as directory:
            fd = os.open(relative.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise MediaError("目标不是普通文件")
                if info.st_size <= 0:
                    raise MediaError("PDF 文件为空")
                if info.st_size > self.media_store.max_pdf_bytes:
                    raise MediaError(
                        f"PDF 超过大小限制（最大 {self.media_store.max_pdf_bytes // (1024 * 1024)} MB）"
                    )
                data = stream.read(self.media_store.max_pdf_bytes + 1)
        if not data.startswith(b"%PDF-"):
            raise MediaError("文件不是有效的 PDF 文档")
        return data, relative.as_posix(), relative.name

    def run(
        self,
        action: str,
        path: str,
        start_page: int | None = None,
        end_page: int | None = None,
        dpi: int = 150,
    ) -> dict[str, Any]:
        if pymupdf is None:
            return tool_error("未安装 pymupdf，无法读取 PDF。请运行 pip install pymupdf。", "dependency_missing")
        try:
            data, canonical_path, display_name = self._read_pdf_bytes(path)
        except FileNotFoundError:
            return tool_error(f"PDF 文件不存在：{path}", "not_found")
        except (MediaError, ValueError, OSError) as exc:
            return tool_error(str(exc), "invalid_pdf")

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            return tool_error(f"无法解析 PDF 文档：{type(exc).__name__}", "invalid_pdf")

        try:
            if doc.is_encrypted:
                return tool_error("PDF 已加密，无法读取内容", "encrypted_pdf")
            page_count = doc.page_count
            if page_count <= 0:
                return tool_error("PDF 不包含任何页面", "invalid_pdf")

            if action == "info":
                return self._info(doc, canonical_path, display_name)
            if action == "text":
                return self._text(doc, canonical_path, start_page, end_page)
            if action == "render":
                return self._render(doc, canonical_path, display_name, start_page, end_page, dpi)
            return tool_error("不支持的 PDF 操作", "invalid_arguments")
        finally:
            doc.close()

    def _info(self, doc, canonical_path: str, display_name: str) -> dict[str, Any]:
        metadata = doc.metadata or {}
        raw_toc = doc.get_toc() or []
        toc = [
            {"level": item[0], "title": redact(str(item[1]))[:200], "page": item[2]}
            for item in raw_toc[:50]
            if len(item) >= 3
        ]
        overview = []
        limit = min(doc.page_count, 100)
        for index in range(limit):
            page = doc.load_page(index)
            text = page.get_text("text").strip()
            images = len(page.get_images(full=False))
            drawings = len(page.get_drawings())
            overview.append({
                "page": index + 1,
                "text_chars": len(text),
                "images": images,
                "likely_visual": len(text) < 40 and (images > 0 or drawings > 0),
            })
        return {
            "path": canonical_path,
            "name": display_name,
            "page_count": doc.page_count,
            "title": redact(str(metadata.get("title") or ""))[:200],
            "toc": toc,
            "pages_overview": overview,
            "overview_truncated": doc.page_count > limit,
        }

    def _page_range(self, page_count: int, start_page: int | None, end_page: int | None, default_span: int, max_span: int) -> tuple[int, int]:
        start = 1 if start_page is None else start_page
        end = min(page_count, start + default_span - 1) if end_page is None else end_page
        if start < 1 or end < start or end > page_count:
            raise ValueError(f"页码范围无效：有效页码为 1 到 {page_count}")
        if end - start + 1 > max_span:
            raise ValueError(f"单次最多读取 {max_span} 页，请缩小页码范围")
        return start, end

    def _text(self, doc, canonical_path: str, start_page: int | None, end_page: int | None) -> dict[str, Any]:
        try:
            start, end = self._page_range(doc.page_count, start_page, end_page, default_span=5, max_span=self.max_text_pages)
        except ValueError as exc:
            return tool_error(str(exc), "invalid_arguments")

        pages = []
        used_chars = 0
        truncated = False
        for page_num in range(start, end + 1):
            raw_text = redact(doc.load_page(page_num - 1).get_text("text"))
            remaining = self.max_text_chars - used_chars
            if remaining <= 0:
                truncated = True
                break
            if len(raw_text) > remaining:
                pages.append({"page": page_num, "text": raw_text[:remaining], "truncated": True})
                used_chars += remaining
                truncated = True
                break
            pages.append({"page": page_num, "text": raw_text, "truncated": False})
            used_chars += len(raw_text)
        result: dict[str, Any] = {
            "path": canonical_path,
            "page_count": doc.page_count,
            "start_page": start,
            "end_page": pages[-1]["page"] if pages else start,
            "pages": pages,
            "truncated": truncated or (end < doc.page_count),
        }
        if pages and pages[-1]["page"] < doc.page_count:
            result["next_page"] = pages[-1]["page"] + 1
        return result

    def _render(
        self,
        doc,
        canonical_path: str,
        display_name: str,
        start_page: int | None,
        end_page: int | None,
        dpi: int,
    ) -> dict[str, Any]:
        if dpi < 72 or dpi > 200:
            return tool_error("dpi 必须在 72 到 200 之间", "invalid_arguments")
        try:
            start, end = self._page_range(
                doc.page_count, start_page, end_page, default_span=1, max_span=self.max_render_pages
            )
        except ValueError as exc:
            return tool_error(str(exc), "invalid_arguments")

        rendered_pages = []
        attachments = []
        for page_num in range(start, end + 1):
            page = doc.load_page(page_num - 1)
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            png_bytes = pixmap.tobytes("png")
            ref = self.media_store.ingest_image_bytes(
                png_bytes,
                source="pdf_page",
                original_name=display_name,
                page=page_num,
            )
            attachments.append(ref)
            rendered_pages.append({
                "page": page_num,
                "width": ref.get("width"),
                "height": ref.get("height"),
                "size_bytes": ref["size_bytes"],
                "attachment_id": ref["id"],
            })
        return {
            "path": canonical_path,
            "page_count": doc.page_count,
            "rendered_pages": rendered_pages,
            "_attachments": attachments,
        }
