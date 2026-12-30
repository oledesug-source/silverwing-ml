# SW-R03 — Reproduction and Operations

All commands below run from the repository root with the existing virtual environment. `PYTHONPATH=.` is required for the test/CLI invocations in this checkout.

## Data and foundation evidence

```bash
PYTHONPATH=. .venv/bin/python scripts/swr03_make_data.py
PYTHONPATH=. .venv/bin/python scripts/swr03_validate_foundation.py
PYTHONPATH=. .venv/bin/python scripts/swr03_validate_checkpoint.py \
  --checkpoint experiments/checkpoints/trained-300/final.pt \
  --output experiments/eval/swr03-checkpoint-strict.json
```

The checkpoint validator accepts one checkpoint per invocation. Do not load `trained-300` and `smoke-full` together on the constrained CPU host.

## Bounded training

```bash
# Guarded source/config/data/test files must be committed first.
PYTHONPATH=. .venv/bin/python scripts/swr03_train.py \
  --config configs/swr03_training.yaml \
  2>&1 | tee experiments/eval/swr03-training.log
PYTHONPATH=. .venv/bin/python scripts/swr03_validate_training.py
```

The configuration pins the initialization checkpoint, tokenizer, training dataset, and expected hashes. A fresh output directory is required; the trainer refuses to overwrite an existing run. Resume uses `resume_from` with the same immutable training configuration and restores data/RNG state.

## Native held-out evaluation

Baseline (v2):

```bash
PYTHONPATH=. .venv/bin/python scripts/swr03_evaluate.py \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --model-config configs/swr02_model.yaml \
  --dataset-hash f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6 \
  --checkpoint-sha256 ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6 \
  --model-id swr02-compact-baseline \
  --output experiments/eval/swr03-baseline-heldout-v2.json
```

Adapted (v2):

```bash
PYTHONPATH=. .venv/bin/python scripts/swr03_evaluate.py \
  --checkpoint experiments/checkpoints/swr03-native/final.pt \
  --model-config configs/swr03_model.yaml \
  --dataset-hash 9a0391bd1a8518eda86b55638211f558a557b94896cfd12868102f335ffc2125 \
  --checkpoint-sha256 970c9db587e0690dcbb70a54f1a7ee6110eb3cb87e5b91e074e271e9077d3ba3 \
  --model-id swr03-compact-adapted \
  --output experiments/eval/swr03-adapted-heldout-v2.json
```

Use `--limit`, `--max-new-tokens`, or `--raw-prompt` only as explicit diagnostic options; the reported capability runs use all 12 items, 12 new tokens, and the canonical template.

## Registry and service smoke

```bash
PYTHONPATH=. .venv/bin/python scripts/swr03_operational.py --action all
```

This registers development models, leaves production empty, and writes `experiments/eval/swr03-service-smoke.json`. It is an in-process smoke test, not a deployment.

## Verification and artifact conventions

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q \
  > experiments/eval/swr03-pytest.log 2>&1
PYTHONPATH=. .venv/bin/python scripts/swr03_independent_verification.py
PYTHONPATH=. .venv/bin/python scripts/swr03_make_reports.py
```

Large `.pt` checkpoints and failed-attempt derived files remain ignored. Small SW-R03 JSON/log evidence is explicitly unignored for auditability. Historical SW-R01 documents and large checkpoint report files are not part of the SW-R03 commit set.
