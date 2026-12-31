"""Training-run ledger: tracking without leaking weights, data or secrets.

Each run gets one directory runs/<run_id>/ with:
  - run.json   : the record (config digest, gate result, git commit, dataset hashes, metrics, artifact hashes)
  - events.jsonl : append-only status events (created, gate_refused, started, finished, failed)

Rules enforced in code (not by convention):
  - records contain hashes, metrics and names only; any value that looks like a weight/data file path or a
    credential is rejected before anything is written;
  - publishing is only possible to a repository that GitHub reports as PRIVATE; a public or unknown
    repository is refused;
  - runs/ is git-ignored, so nothing is committed unless publish() is explicitly called.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".gguf", ".ckpt", ".onnx")
DATA_SUFFIXES = (".jsonl", ".parquet", ".arrow")
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


class LedgerRefused(ValueError):
    """A record or publish request was rejected by a safety rule."""


def check_value(key: str, value) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            check_value(f"{key}.{k}", v)
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            check_value(f"{key}[{i}]", v)
        return
    if isinstance(value, str):
        low = value.lower()
        if low.endswith(WEIGHT_SUFFIXES):
            raise LedgerRefused(f"{key}: weight file reference not allowed in a record ({value})")
        if low.endswith(DATA_SUFFIXES) and not key.endswith(("dataset_name", "dataset_release")):
            raise LedgerRefused(f"{key}: dataset file reference not allowed; record its hash instead ({value})")
        for pat in SECRET_PATTERNS:
            if pat.search(value):
                raise LedgerRefused(f"{key}: value matches a credential pattern; refused")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Run:
    def __init__(self, config_path: str, purpose: str, run_id: str | None = None):
        import secrets
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = run_id or f"{stamp}-{Path(config_path).stem}-{secrets.token_hex(3)}"
        self.dir = RUNS / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        cfg = ROOT / config_path
        self.record = {
            "schema": "silverwing-run-v1",
            "run_id": self.run_id,
            "purpose": purpose,
            "created_at": _now(),
            "config_path": config_path,
            "config_sha256": sha256_file(cfg) if cfg.exists() else None,
            "git_commit": git_commit(),
            "status": "created",
            "gate": None,
            "datasets": [],
            "artifacts": [],
            "metrics": {},
            "privacy": "no weights, no dataset contents, no credentials in this record",
        }
        self._save("created")

    def _event(self, name: str, detail: dict | None = None) -> None:
        with (self.dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": _now(), "event": name, **(detail or {})}, ensure_ascii=False) + "\n")

    def _save(self, event: str) -> None:
        check_value("record", self.record)
        (self.dir / "run.json").write_text(json.dumps(self.record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._event(event, {"status": self.record["status"]})

    def set_gate(self, open_: bool, reasons: list[str]) -> None:
        self.record["gate"] = {"open": open_, "reasons": reasons}
        if not open_:
            self.record["status"] = "refused_by_gate"
        self._save("gate_" + ("open" if open_ else "refused"))

    def add_dataset(self, name: str, sha256: str, release: str | None = None) -> None:
        self.record["datasets"].append({"name": name, "sha256": sha256, "release": release})
        self._save("dataset_recorded")

    def add_artifact(self, name: str, path: Path) -> None:
        self.record["artifacts"].append({"name": name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                                         "location": "local only (not in git)"})
        self._save("artifact_recorded")

    def finish(self, status: str, metrics: dict | None = None) -> None:
        self.record["status"] = status
        self.record["finished_at"] = _now()
        if metrics:
            self.record["metrics"].update(metrics)
        self._save("finished")


def publish(run_id: str, repo: str) -> None:
    """Commit one run record to a PRIVATE repository. Refuses public or unknown repositories."""
    r = subprocess.run(["gh", "api", f"repos/{repo}", "--jq", ".private"], capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip() != "true":
        raise LedgerRefused(f"publish refused: {repo} is not confirmed private by GitHub")
    src = RUNS / run_id / "run.json"
    check_value("publish", json.loads(src.read_text(encoding="utf-8")))
    raise NotImplementedError("publish transport is set up once a private ledger repository exists")


if __name__ == "__main__":
    import sys
    print("run_ledger: library module; use scripts/launch_run.py", file=sys.stderr)
