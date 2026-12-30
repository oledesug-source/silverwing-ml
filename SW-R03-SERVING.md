# SW-R03 — Registry and Inference Service

## Registry

`configs/swr03_registry.json` uses schema `swr03-model-registry-v1` with separate namespaces:

| Environment | Models |
|---|---|
| Development | `swr02-compact-baseline`, `swr03-compact-adapted` |
| Production | **empty** |

Entries pin checkpoint path/SHA-256, model config, tokenizer directory, dataset hash, prompt template, greedy decoding settings, and `production_ready: false`. Registration verifies checkpoint bytes and asset paths. Promotion is explicit and never marks a model production-ready; no SW-R03 model was promoted.

## Service contract

`foundation/swr03/service.py` provides:

- `available_models()` and `switch_model(model_id)` with strict adapter loading;
- `health()` with loaded/active model, environment, available models, and qualification flags;
- `generate()` and `stream()` with prompt/budget validation and structured `ServiceError` codes;
- `evaluate()` for native benchmark execution;
- `unload()` for releasing the active adapter.

The adapter preserves raw generated IDs/text separately from visible text and uses the same canonical prompt template as training. Streaming uses greedy decoding and no-gradient model calls.

## Operational smoke evidence

`experiments/eval/swr03-service-smoke.json` records an in-process run:

- health before switching: `no_model`;
- switched model: `swr03-compact-adapted`;
- health after switching: `ok`, loaded, active model set;
- generation and streaming produced matching token IDs `[50, 14, 14, 14]`;
- one-item native evaluation completed with 0 parsed/0 correct and no execution error;
- production registry remains empty and `production_ready: false`.

This verifies the service workflow, not model quality or a production deployment. No HTTP server or Diah integration is claimed.
