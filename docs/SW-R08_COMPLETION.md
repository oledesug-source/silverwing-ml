# SW-R08 completion records

Commit: `3c5d89f` on `arena/300b0dca-silverwing-ml`. Full suite in a fresh clone of that commit:
**492 passed, 0 failed** (`python -m pytest tests`, Python 3.11, torch 2.16.0+cu132 CPU).
A copy without `.git` fails 18 repo-guard tests by design; do not run the suite from such a copy.

| ID | Area | Finding | Root cause | Correction | Regression test | Security impact | Status |
|---|---|---|---|---|---|---|---|
| A1 | gitignore | `.gitignore` tail was UTF-16LE; ignore rules were silently lost | Corrupt file encoding | Rewrote as UTF-8; `experiments/smoke/` added | `test_swr08_repo_guard.py`; `git check-ignore -v a.zip` → `.gitignore:52:*.zip` | Uncommitted files could bypass the clean-tree guard | fixed |
| A2 | BPE | `"abc"` with merges `[(a,b),(ab,c)]` gave `[260,103]`, reference `[261]` | Merges applied out of rank order | `encode_with_merges` applies lowest rank first | `test_swr08_tokenizer.py`; random probe 0/3000 mismatches | Tokenisation drift changes eval inputs | fixed |
| A3 | batched generation | `["hi","hello world"]` produced different tokens from single-prompt decoding | Padding and unequal lengths were batched | Batching only for equal-length prompts; otherwise per-prompt | `test_swr08_core.py` batched parity | Wrong answers attributed to the wrong prompt | fixed |
| A4 | KV-cache causality | Chunked vs full logits differed by 0.10466 | Attention mask used relative, not absolute, positions | Causal mask on absolute positions | `test_swr08_core.py`; diff now < 1e-5 | Leaks future tokens in cached generation | fixed |
| A5 | context length | Over-long prompts silently truncated or overflowed | No validation | `ContextLengthError`, `validate_generation_request` | `test_swr08_core.py`; CLI exits 2 | Silent misbehaviour | fixed |
| A6 | `_generate_single` string input | Raw string input fails (expects token IDs) | Unconfirmed; `generate()` is the working path | Not modified | none | none | partially fixed (root cause unconfirmed; use `generate()`) |
| B1 | checkpoint loading | `torch.load(weights_only=False)` on external files | Unrestricted pickle | `weights_only=True`; sha256 optional; legacy path only via `load_trusted_legacy_checkpoint(trusted_artifact=True)` | `test_swr08_checkpoint.py` (20) | Arbitrary code execution from untrusted checkpoints | fixed |
| B2 | math verification | `_verify_answer` accepted "not correct" | Substring matching | `VerificationStatus`, `parse_verification` | `test_intelligence_math.py`; `test_swr08_security.py` | Wrong answers scored as correct | fixed (solver regression tests in `test_swr08_security.py`) |
| B3 | tool protocol | Used `eval`; top-level JSON arrays and `1e400`→`inf` accepted | Unsafe parsing | JSON or `name=value`; `safe_arithmetic` AST allowlist; `isfinite` checks | `test_intelligence_tools.py` (18); `test_swr08_security.py` | `eval` on model output = code execution | fixed |
| B4 | HTTP serving | Default bound externally; `/info` attribute mismatch; `serve()` import failure | Defaults and wiring | Loopback default; token required for external host; fixed wiring | `test_swr08_serving.py`; `test_serving.py` (51 total) | Unauthenticated remote access | fixed |
| B5 | contamination | Audit passed with no benchmarks; per-benchmark ratio returned 1.0 | Empty-set pass; shared ratio | Fail closed (`ContaminationAuditError`); independent ratios | `test_swr08_contamination.py` (22) | False clean-data claims | fixed |
| B6 | metric overflow | `math.exp` gave `inf` for loss 800 | No overflow guard | `perplexity_from_loss` (NaN and negative rejected) at six sites | `test_swr08_metrics.py` (4): normal, overflow→inf, NaN, negative rejected | Misleading metrics in reports | fixed |
| C1 | packaging / fresh install | `numpy` runtime dependency unused; no package allowlist; `foundation/__init__.py` missing | Stale packaging | Dropped numpy; setuptools allowlist; `__init__.py` added | `pip install -e .` in fresh venv; imports verified | none | fixed |
| C2 | artifact bootstrap | `experiments/tokenizer/config.json` missing | Derived artifact not in repo | `scripts/bootstrap_artifacts.py check/smoke`; smoke labelled SYNTHETIC | `test_swr08_artifacts.py` (4) | Smoke output could be mistaken for a real model | partially fixed: check works; production tokenizer must be regenerated from corpus (not present) |
| C3 | CI | No CI on this branch | Missing workflow | `.github/workflows/ci.yml` added (tests, smoke check, CLI help) | YAML parsed locally | none | **blocked**: not run on GitHub Actions from this sandbox; no CI result claimed |
| C4 | CLI | `generate.py` tracebacks on bad input; ambiguous overrides | Unhandled errors | Clean errors; exit 2; explicit `None` overrides | `test_swr08_cli.py` (2); exit code 2 verified | none | fixed |
| C5 | benchmark performance | Adapter re-encoded the full window per token | Full recompute per step | Greedy path uses KV-cache generator; overflow keeps legacy window | `test_swr08_benchmark_parity.py` (3) | none | fixed (no throughput measurement taken) |
| C6 | docs | Windows-only commands; missing artifact and quick-start docs | Platform-specific paths | `docs/ARTIFACTS.md`, `docs/QUICKSTART.md`; commands made platform-neutral | Commands checked against script `--help` | none | fixed |
| D | model requalification | Not started | Requires production checkpoint and corpus, neither in repo | None | none | none | **blocked**: preflight fails at `experiments/tokenizer/config.json` |

## Notes
- Historical checkpoints, reports and benchmarks are unchanged. No `.pt` weights exist in the workspace.
- No major training run was started. Training refuses a dirty tree.
- The synthetic smoke model is not a pretrained or capable model and must not be reported as a result.
