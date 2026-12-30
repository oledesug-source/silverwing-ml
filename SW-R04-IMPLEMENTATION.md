# SW-R04 — Implementation and Reproduction

## Scope

SW-R04 evaluates newly authored held-out fixtures against preserved native Silverwing checkpoints. It does not train a model, download pretrained weights, modify serving compatibility, or qualify a production model.

The release is `benchmarks/swr04/items.json` (`swr04-held-out-v1`, protocol `swr04-protocol-v3`). The historical `benchmarks/swr03/heldout.jsonl` is preserved separately and is not merged into this release.

## Tracks

- **Native-only:** all 17 items, no tool schemas or tool engine. The three tool-marked fixtures use their direct-answer `native_prompt` variants in this track.
- **Permissioned tool-assisted:** only the three `tool_assisted` items, with explicit `--allow-tools`. Calls, arguments, observations, final generations, and errors are recorded separately. A valid call is executed only when its name is in the two-tool allowlist.
- The tool engine has separate known-answer arithmetic and printed-Python tests. A model's failure to emit a valid call is not evidence that the engine is broken, and an engine selftest is not evidence of model tool capability. Python uses namespace/resource controls but **does not provide filesystem isolation** (`filesystem_isolation=false`); it is restricted to a disposable development environment with no credentials or trusted workspace data.

The common generation contract is greedy/zero-temperature decoding with a 48-token first-round budget. Tool follow-up retains the task, caps the observation sent to the model at 32 characters, and uses at most 16 new tokens; full observations remain in raw evidence. The compact-model worst-case follow-up was checked against its 128-token context.

## Native reproduction

Use `configs/swr04_native_manifest.json` for the expected checkpoint paths, configuration, dataset bindings, and SHA-256 values. Always set `PYTHONPATH=.` and run one checkpoint at a time:

```bash
PYTHONPATH=. .venv/bin/python scripts/swr04_evaluate_native.py \
  --checkpoint experiments/checkpoints/swr03-native/final.pt \
  --model-config configs/swr03_model.yaml \
  --dataset-hash 9a0391bd1a8518eda86b55638211f558a557b94896cfd12868102f335ffc2125 \
  --checkpoint-sha256 970c9db587e0690dcbb70a54f1a7ee6110eb3cb87e5b91e074e271e9077d3ba3 \
  --model-id swr03-final --mode native_only --max-new-tokens 48 \
  --output experiments/eval/swr04-swr03-final-native_only-final.json
```

For the tool track, add `--mode tool_assisted --allow-tools` and use the corresponding `*-tool_assisted-final.json` output. The runner refuses tool permission in native-only mode. Do not run large checkpoints concurrently.

`scripts/swr04_context_probe.py` measures prefill, one cached decode when the context is not full, KV-cache bytes, finite logits, and RSS. It is infrastructure telemetry, not a quality benchmark.

## Pretrained candidates

`configs/pretrained_candidates.json` contains eight research candidates pinned by immutable upstream revision and artifact hashes. These entries are metadata, not local results. No pretrained weights or real Transformers/HTTP adapter were loaded for the final native matrix.

A real local Transformers run requires:

1. The exact candidate key and matching revision/model type/tool format/quantization.
2. An exact Hugging Face revision cache path, or a `local_dir` snapshot carrying `swr04_snapshot_provenance.json` written by the explicit download path.
3. Successful SHA-256 verification of every snapshot file and every required weight/tokenizer artifact.
4. For Olala, human review of its custom code and a review manifest whose hashes match the actual snapshot files, plus NOTICE review.

Downloads are never implicit. `--allow-download` requires an explicit snapshot directory and still verifies hashes before model construction. HTTP/GGUF evaluation is refused by this CLI until the endpoint can attest that it loaded the exact artifact; a server model name or a local GGUF hash alone is insufficient.

Example shape (only after installing a compatible runtime and reviewing resources):

```bash
PYTHONPATH=. .venv/bin/python scripts/swr04_evaluate_pretrained.py \
  --candidate-key qwen3-0.6b --snapshot-dir /path/to/exact/revision/snapshot \
  --mode native_only --output experiments/eval/swr04-qwen3-0.6b-native_only-final.json
```

The resulting evidence is marked as a real local pretrained run only after those checks; the SW-R04 gate still does not infer production readiness.

## Reports and independent audit

```bash
PYTHONPATH=. .venv/bin/python scripts/swr04_make_reports.py
PYTHONPATH=. .venv/bin/python -m pytest -q > experiments/eval/swr04-pytest-final.log 2>&1
PYTHONPATH=. .venv/bin/python scripts/swr04_verify.py
```

The verifier recomputes checkpoint/evidence hashes, config and tokenizer digests, per-item counts, deterministic rescoring, context/tool probes, and candidate status. It writes `SW-R04-INDEPENDENT-VERIFICATION.json` and `SW-R04-COMPLETION-GATE.json`.

Current result: **native capability failed; tool-model capability failed; pretrained qualification blocked; production readiness false.**
