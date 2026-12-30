# SW-R06 — Runtime Qualification

Runtime execution verified: **True**. Production readiness: **false**.

Model SHA-256: `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53`.
Runtime: llama-cpp-python 0.3.38; Transformers 4.57.6; Torch 2.5.1+cu124.
Platform: Linux-6.1.158+-x86_64-with-glibc2.36.

| Probe | Result | Evidence |
|---|---|---|
| `artifact_loaded` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `actual_chat_template` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `thinking_non_thinking_probe` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `streaming` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `output_limits` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `repetition_control_configuration` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `eos_termination` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `restart_reload` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `context_limit_enforced` | passed | `experiments/eval/swr06-runtime-qualification.json` |
| `native_gguf_loader_reload` | passed | `experiments/eval/swr06-runtime-qualification.json` |

## Raw execution example

The direct GGUF adapter rendered the model's own chat template and generated a real response. The full rendered prompts, token IDs, finish reasons, and stream chunks are in `experiments/eval/swr06-runtime-qualification.json`.

## Qualifications

- SmolLM2's GGUF template has no thinking-mode control. Both `enable_thinking=True` and `False` were probed; identical renderings are recorded and thinking support is **not claimed**.
- The execution context is capped at 2,048 tokens for this CPU qualification even though GGUF metadata declares 8,192. Over-context requests are rejected and recorded as configuration limits, not neural failures.
- Streaming, output caps, repetition settings, EOS termination, restart/reload, and context enforcement are infrastructure checks, not intelligence thresholds.
- No model was marked loaded merely because a file existed: the runtime JSON contains actual load and generation evidence.
