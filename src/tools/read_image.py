"""Bounded read-only image tool inside a workspace for multimodal vision models."""
from __future__ import annotations

import os
import stat
from typing import Any

from ..common.media import MediaError, MediaStore
from ..common.tool_errors import tool_error
from .read_only import ProjectFilesTool


class ReadImageTool:
    name = "read_image"
    definition = {
        "type": "function",
        "function": {
            "name": name,
            "description": "只读工作区内的本地图片文件（PNG/JPEG/WEBP/GIF），将图片加载到本轮视觉上下文中以供查看分析。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "项目工作区内的相对图片路径，例如 docs/architecture.png",
                    },
                },
                "required": ["path"],
            },
        },
    }

    def __init__(self, files: ProjectFilesTool, media_store: MediaStore) -> None:
        self.files = files
        self.media_store = media_store

    def run(self, path: str) -> dict[str, Any]:
        try:
            resolved = self.files._path(path)
            relative = resolved.relative_to(self.files.root)
            with self.files._directory(relative.parent.parts) as directory:
                fd = os.open(relative.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise MediaError("目标不是普通文件")
                    if info.st_size <= 0:
                        raise MediaError("图片文件为空")
                    if info.st_size > self.media_store.max_bytes:
                        raise MediaError(
                            f"图片超过大小限制（最大 {self.media_store.max_bytes // (1024 * 1024)} MB）"
                        )
                    data = stream.read(self.media_store.max_bytes + 1)
            ref = self.media_store.ingest_image_bytes(
                data,
                source="tool_read_image",
                original_name=relative.name,
            )
            result: dict[str, Any] = {
                "path": relative.as_posix(),
                "mime_type": ref["mime_type"],
                "size_bytes": ref["size_bytes"],
                "attachment_id": ref["id"],
                "_attachments": [ref],
            }
            if "width" in ref and "height" in ref:
                result["width"] = ref["width"]
                result["height"] = ref["height"]
            return result
        except FileNotFoundError:
            return tool_error(f"图片文件不存在：{path}", "not_found")
        except (MediaError, ValueError, OSError) as exc:
            return tool_error(str(exc), "invalid_image")
