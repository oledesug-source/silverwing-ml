"""Path-confined file operations with symlink and traversal protection."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path


class FileEngine:
    name = "file"
    version = "path-confinement-v1"

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else Path(tempfile.mkdtemp(prefix="silverwing-files-")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("file path must be a non-empty relative path")
        candidate = (self.root / relative).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("file path escapes the configured root") from exc
        # Resolve also rejects symlink escapes; an existing symlink inside the
        # root is allowed only when its target remains confined.
        return candidate

    def execute(self, operation: str, **kwargs):
        if operation == "write":
            path = self._path(kwargs["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            content = kwargs.get("content", "")
            if not isinstance(content, str):
                raise ValueError("content must be text")
            path.write_text(content, encoding="utf-8")
            return {"path": str(path.relative_to(self.root)), "bytes": len(content.encode("utf-8")), "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
        if operation == "read":
            path = self._path(kwargs["path"])
            content = path.read_text(encoding="utf-8")
            return {"path": str(path.relative_to(self.root)), "content": content, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
        if operation == "list":
            path = self._path(kwargs.get("path", "."))
            if not path.is_dir():
                raise ValueError("list path is not a directory")
            return {"path": str(path.relative_to(self.root)), "entries": sorted(item.name for item in path.iterdir())}
        if operation == "hash":
            path = self._path(kwargs["path"])
            return {"path": str(path.relative_to(self.root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        raise ValueError(f"unsupported file operation: {operation}")
