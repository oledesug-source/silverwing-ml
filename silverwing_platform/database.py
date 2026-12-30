"""SQLite execution confined to a caller-owned temporary database."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path


class DatabaseEngine:
    name = "database"
    version = sqlite3.sqlite_version

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            self.directory = Path(tempfile.mkdtemp(prefix="silverwing-sqlite-"))
            self.path = self.directory / "swr02.db"
            self.temporary = True
        else:
            self.path = Path(path).resolve()
            self.directory = self.path.parent
            self.temporary = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT NOT NULL, value REAL NOT NULL)")

    def execute(self, operation: str, **kwargs):
        if operation == "insert":
            rows = kwargs.get("rows", [])
            if not isinstance(rows, list) or not rows:
                raise ValueError("rows must be a non-empty list")
            with sqlite3.connect(self.path) as connection:
                connection.executemany("INSERT INTO items(name, value) VALUES (?, ?)", [(str(row["name"]), float(row["value"])) for row in rows])
                count = connection.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            return {"inserted": len(rows), "total_rows": int(count), "database": str(self.path), "temporary": self.temporary}
        if operation == "query":
            sql = kwargs.get("sql", "")
            if not isinstance(sql, str) or not sql.lstrip().upper().startswith("SELECT") or ";" in sql:
                raise ValueError("query operation permits one read-only SELECT statement")
            # A read-only connection prevents this operation from writing even
            # if a caller supplies a crafted SELECT with side-effect functions.
            uri = f"file:{self.path}?mode=ro"
            with sqlite3.connect(uri, uri=True) as connection:
                cursor = connection.execute(sql)
                columns = [item[0] for item in cursor.description or []]
                rows = cursor.fetchall()
            return {"columns": columns, "rows": [list(row) for row in rows], "row_count": len(rows), "database": str(self.path), "temporary": self.temporary}
        if operation == "aggregate":
            with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as connection:
                row = connection.execute("SELECT COUNT(*), COALESCE(SUM(value), 0), COALESCE(AVG(value), 0) FROM items").fetchone()
            return {"count": int(row[0]), "sum": float(row[1]), "mean": float(row[2]), "database": str(self.path), "temporary": self.temporary}
        raise ValueError(f"unsupported database operation: {operation}")
