# Quickstart (Linux, macOS, Windows)

Commands are platform-neutral and run from the repository root.

```
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\activate
pip install -e ".[dev]"   # or: pip install -r requirements.txt && pip install -e . --no-deps
```

`torch` is a runtime dependency installed separately if your platform needs a specific wheel
(see https://pytorch.org).

## Tests

```
python -m pytest tests
```

Some training tests call the repository guard, which needs a git checkout with a clean tree.
Run them from a clone, not from a copy without `.git`.

## Check artifacts, then generate

```
python scripts/bootstrap_artifacts.py check --tokenizer-dir experiments/tokenizer
python scripts/generate.py --checkpoint <path-to-checkpoint.pt> --prompt "Hello"
```

`generate.py` exits with code 2 for invalid requests (e.g. prompt exceeds context) and prints
`error: cannot load model: ...` if the checkpoint is missing or invalid.

## Dev server

The HTTP server binds to `127.0.0.1` by default. Exposing it on other interfaces must be explicit
(see `serving/runtime/runtime.py`).

## Training

Training refuses to start on a dirty git tree (`require_clean_repo`). Commit or stash first.
