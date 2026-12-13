"""Bounded read-only image tool for workspace and user-authorized external directories."""
from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import Any

from ..common.media import MediaError, MediaStore, read_authorized_external_file
from ..common.tool_errors import tool_error
from .read_only import ProjectFilesTool


class ReadImageTool:
    name = "read_image"
    definition = {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "只读本地图片文件（PNG/JPEG/WEBP/GIF）并加载到本轮视觉上下文中以供查看分析。"
                "支持项目工作区内的相对路径，以及用户本轮明确提供的外部目录内的绝对路径（切勿复制图片到工作区）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "工作区内相对路径，或用户明确提供的外部目录内绝对图片路径",
                    },
                },
                "required": ["path"],
            },
        },
    }

    def __init__(self, files: ProjectFilesTool, media_store: MediaStore) -> None:
        self.files = files
        self.media_store = media_store
        self._authorized_dirs: list[Path] = []

    def authorize_directory(self, directory: str | Path) -> None:
        resolved = Path(directory).expanduser().resolve()
        if resolved.is_dir() and resolved not in self._authorized_dirs:
            self._authorized_dirs.append(resolved)

    def run(self, path: str) -> dict[str, Any]:
        try:
            external = read_authorized_external_file(
                path,
                self._authorized_dirs,
                max_bytes=self.media_store.max_bytes,
                blocked_paths=self.files.blocked_paths,
            )
            if external is not None:
                data, resolved_ext = external
                display_path = str(resolved_ext)
                original_name = resolved_ext.name
            else:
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
                display_path = relative.as_posix()
                original_name = relative.name
            ref = self.media_store.ingest_image_bytes(
                data,
                source="tool_read_image",
                original_name=original_name,
            )
            result: dict[str, Any] = {
                "path": display_path,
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
