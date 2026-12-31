"""SW-R08A: .gitignore integrity and fail-closed repository cleanliness guard.

Each test builds a throwaway git repository that carries the real project
``.gitignore`` and points ``foundation.training.repo`` at it. The real
checkout is never modified.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import foundation.training.repo as repo_guard

REAL_ROOT = Path(__file__).resolve().parents[1]
REAL_GITIGNORE = REAL_ROOT / ".gitignore"


def _git(cwd: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "PATH": subprocess.os.environ["PATH"],
            "HOME": str(cwd),
        },
    )
    return out.stdout


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "repo"
    (root / "foundation").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "tests").mkdir()
    shutil.copyfile(REAL_GITIGNORE, root / ".gitignore")
    (root / "foundation" / "__init__.py").write_text("", encoding="utf-8")
    (root / "configs" / "base.yaml").write_text("a: 1\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    monkeypatch.setattr(repo_guard, "ROOT", root)
    return root


# --------------------------------------------------------------------------- #
# .gitignore integrity
# --------------------------------------------------------------------------- #


def test_gitignore_is_utf8_without_nul_bytes() -> None:
    data = REAL_GITIGNORE.read_bytes()
    assert b"\x00" not in data, "UTF-16 NUL bytes would be read as a wildcard"
    data.decode("utf-8")  # comments may legitimately contain UTF-8 punctuation
    assert b"\r" not in data, "CRLF line endings are not expected in .gitignore"


def test_gitignore_contains_intended_zip_rule_only_once() -> None:
    lines = REAL_GITIGNORE.read_text(encoding="utf-8").splitlines()
    assert lines.count("*.zip") == 1
    # The corrupted artefact decoded as a bare "*" line; no such line may exist.
    assert "*" not in [line.strip() for line in lines]


def test_real_repo_ignores_zip_and_weights_but_not_source() -> None:
    """Run ``git check-ignore`` against the real checkout (read-only)."""
    if not (REAL_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    probe_ignored = ["archive.zip", "experiments/checkpoints/best.pt"]
    probe_visible = ["foundation/new_module.py", "configs/new.yaml", "tests/test_new.py"]
    for name in probe_ignored:
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", name], cwd=REAL_ROOT, capture_output=True
        )
        assert result.returncode == 0, f"{name} should be ignored"
    for name in probe_visible:
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", name], cwd=REAL_ROOT, capture_output=True
        )
        assert result.returncode == 1, f"{name} must not be ignored"


# --------------------------------------------------------------------------- #
# New files are visible to git
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "relpath",
    ["foundation/new_module.py", "configs/new_run.yaml", "tests/test_new_feature.py"],
)
def test_new_untracked_files_are_visible(repo: Path, relpath: str) -> None:
    target = repo / relpath
    target.write_text("x = 1\n", encoding="utf-8")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert f"?? {relpath}" in status
    assert repo_guard.git_is_clean() is False


def test_zip_and_weight_artifacts_stay_ignored(repo: Path) -> None:
    (repo / "data.zip").write_bytes(b"PK\x03\x04")
    (repo / "experiments").mkdir()
    (repo / "experiments" / "best.pt").write_bytes(b"\x80\x02")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert "data.zip" not in status
    assert "best.pt" not in status
    # Ignored artefacts alone must not dirty the guarded state.
    assert repo_guard.git_is_clean() is True


# --------------------------------------------------------------------------- #
# Guard behaviour: fail closed
# --------------------------------------------------------------------------- #


def test_clean_repo_passes_and_returns_commit(repo: Path) -> None:
    assert repo_guard.git_is_clean() is True
    commit = repo_guard.require_clean_repo()
    assert len(commit) == 40


def test_guard_detects_modified_tracked_file(repo: Path) -> None:
    (repo / "configs" / "base.yaml").write_text("a: 2\n", encoding="utf-8")
    assert repo_guard.git_is_clean() is False
    with pytest.raises(RuntimeError, match="committed repository"):
        repo_guard.require_clean_repo()


def test_guard_detects_untracked_file(repo: Path) -> None:
    (repo / "tests" / "test_probe.py").write_text("def test_x(): pass\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="committed repository"):
        repo_guard.require_clean_repo()


def test_guard_detects_staged_but_uncommitted_change(repo: Path) -> None:
    (repo / "foundation" / "staged.py").write_text("y = 2\n", encoding="utf-8")
    _git(repo, "add", "foundation/staged.py")
    assert repo_guard.git_is_clean() is False


def test_guard_fails_closed_outside_git(tmp_path: Path, monkeypatch) -> None:
    plain = tmp_path / "not_git"
    plain.mkdir()
    monkeypatch.setattr(repo_guard, "ROOT", plain)
    with pytest.raises(RuntimeError):
        repo_guard.git_is_clean()
    with pytest.raises(RuntimeError):
        repo_guard.require_clean_repo()


def test_training_entrypoint_refuses_dirty_repo(repo: Path, monkeypatch) -> None:
    """A training run must not start when guarded files are uncommitted."""
    from foundation.training import repo as guard_module

    (repo / "foundation" / "dirty.py").write_text("z = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        guard_module.require_clean_repo()
