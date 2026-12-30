# SW-R02 — Operational Workflows

Run commands from the repository root with `.venv/bin/python`. Training requires the guarded source paths to be committed. Generated corpora, tokenizers, and `.pt` checkpoints are derived artifacts and are ignored by Git; small SW-R02 JSON evidence and checkpoint sidecars are committed for auditability. Provenance is recorded in `experiments/README.md` and the SW-R02 reports.

## 1. Prepare and verify data

```bash
.venv/bin/python scripts/swr02_prepare_data.py --force
.venv/bin/python scripts/swr02_make_training_subset.py --force
.venv/bin/python scripts/swr02_make_benchmarks.py
```

The preparation script refuses to overwrite non-SW-R02 data and verifies original-tree preservation. The benchmark generator writes deterministic fixtures and the contamination report.

## 2. Initialize and train

```bash
.venv/bin/python scripts/swr02_make_initial_checkpoint.py
.venv/bin/python scripts/train.py --config configs/swr02_training.yaml
```

The training config loads `experiments/checkpoints/swr02-initial/initial.pt` with strict provenance. To use the operational wrapper instead:

```bash
.venv/bin/python scripts/swr02_operational.py validate
.venv/bin/python scripts/swr02_operational.py train
.venv/bin/python scripts/swr02_operational.py status
```

## 3. Full validation and benchmarks

```bash
final_hash=$(python -c 'import json; print(json.load(open("experiments/checkpoints/swr02-native/training_report.json"))["final_checkpoint_sha256"])')

.venv/bin/python scripts/swr02_evaluate_native.py \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --output experiments/eval/swr02-final-validation.json

.venv/bin/python scripts/swr02_benchmark.py \
  --benchmark benchmarks/swr02/native-math.jsonl --mode native \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --model-config configs/swr02_model.yaml --tokenizer experiments/tokenizer \
  --expected-dataset-hash f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6 \
  --output experiments/eval/swr02-native-raw.json

.venv/bin/python scripts/swr02_benchmark.py \
  --benchmark benchmarks/swr02/native-math.jsonl --mode tool_augmented \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --model-config configs/swr02_model.yaml --tokenizer experiments/tokenizer \
  --expected-dataset-hash f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6 \
  --output experiments/eval/swr02-tool-math-raw.json

.venv/bin/python scripts/swr02_benchmark.py \
  --benchmark benchmarks/swr02/capabilities.jsonl --mode tool_augmented \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --model-config configs/swr02_model.yaml --tokenizer experiments/tokenizer \
  --expected-dataset-hash f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6 \
  --output experiments/eval/swr02-capabilities-raw.json
```

The operational wrapper supports the same operations with fixture filenames, for example:

```bash
.venv/bin/python scripts/swr02_operational.py native-eval \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --benchmark native-math.jsonl --limit 1 \
  --output experiments/eval/swr02-operational-native-smoke.json

.venv/bin/python scripts/swr02_operational.py tool-eval \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --expected-checkpoint-sha256 "$final_hash" \
  --benchmark native-math.jsonl --limit 1 \
  --output experiments/eval/swr02-operational-tool-smoke.json
```

## 4. Conformance, hardware, and independent checks

```bash
.venv/bin/python scripts/swr02_engine_conformance.py
.venv/bin/python scripts/swr02_hardware_qualification.py
.venv/bin/python scripts/swr02_independent_verification.py
.venv/bin/python scripts/swr02_operational.py validate
.venv/bin/python scripts/swr02_operational.py status
.venv/bin/python -m pytest -q
```

A direct tool invocation is also available:

```bash
.venv/bin/python scripts/swr02_operational.py tool math solve '{"question":"Compute 40 + 2."}'
```

The hardware report must be read with its qualification field. In this environment it is `partially_qualified_cpu_only`; no accelerator result is inferred.
