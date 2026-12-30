# SW-R06 — Model Comparison

## Evaluated checkpoints

| Checkpoint | Math | General | Unified diagnostic | Regression | Tool valid calls | Tool task completion | Formal category result |
|---|---|---|---|---|---|---|---|
| Unadapted external GGUF (`gguf-base`) | 0/550 correct (0.000%); parsed 0/550 | 13/125 correct (10.400%); parsed 55/125 | 0/320 correct (0.000%); parsed 0/320 | 2/46 correct (4.348%); parsed 24/46 | 0.000% | 0.000% | 0/12 formal categories passed |
| Silverwing-specific LoRA derivative (`adapted`) | 0/550 correct (0.000%); parsed 32/550 | 23/125 correct (18.400%); parsed 87/125 | 2/320 correct (0.625%); parsed 19/320 | 3/46 correct (6.522%); parsed 24/46 | 0.000% | 0.000% | 0/12 formal categories passed |

## Runtime comparability

The unadapted baseline was executed with direct llama.cpp GGUF inference. The adapted checkpoint was executed with Transformers' native GGUF loader plus LoRA. The runtime probe passed a single-prompt GGUF/HF parity check, but that is not broad tensor/logprob equivalence; these scores are observational and are not a controlled runtime ablation.

## Exact failing categories

### `gguf-base`
- `math/arithmetic`: **failed**, actual 0.0, threshold 0.95, correct 0/100.
- `math/fractions`: **failed**, actual 0.0, threshold 0.9, correct 0/100.
- `math/algebra`: **failed**, actual 0.0, threshold 0.85, correct 0/100.
- `math/multi_step`: **failed**, actual 0.0, threshold 0.8, correct 0/100.
- `math/calculus`: **failed**, actual 0.0, threshold 0.75, correct 0/50.
- `math/linear_algebra`: **failed**, actual 0.0, threshold 0.8, correct 0/50.
- `math/probability_statistics`: **failed**, actual 0.0, threshold 0.8, correct 0/50.
- `general/instruction_following`: **failed**, actual 0.12, threshold 0.9, correct 3/25.
- `general/comprehension`: **failed**, actual 0.0, threshold 0.85, correct 0/25.
- `general/logical_reasoning`: **failed**, actual 0.4, threshold 0.8, correct 10/25.
- `general/scientific_qa`: **failed**, actual 0.0, threshold 0.8, correct 0/25.
- `general/programming`: **failed**, actual 0.0, threshold 0.8, correct 0/25.
- `tool/valid_structured_calls`: **failed**, actual 0.0, threshold 0.9, correct 0/18.
- `tool/successful_task_completion`: **failed**, actual 0.0, threshold 0.85, correct 0/18.

### `adapted`
- `math/arithmetic`: **failed**, actual 0.0, threshold 0.95, correct 0/100.
- `math/fractions`: **failed**, actual 0.0, threshold 0.9, correct 0/100.
- `math/algebra`: **failed**, actual 0.0, threshold 0.85, correct 0/100.
- `math/multi_step`: **failed**, actual 0.0, threshold 0.8, correct 0/100.
- `math/calculus`: **failed**, actual 0.0, threshold 0.75, correct 0/50.
- `math/linear_algebra`: **failed**, actual 0.0, threshold 0.8, correct 0/50.
- `math/probability_statistics`: **failed**, actual 0.0, threshold 0.8, correct 0/50.
- `general/instruction_following`: **failed**, actual 0.4, threshold 0.9, correct 10/25.
- `general/comprehension`: **failed**, actual 0.0, threshold 0.85, correct 0/25.
- `general/logical_reasoning`: **failed**, actual 0.4, threshold 0.8, correct 10/25.
- `general/scientific_qa`: **failed**, actual 0.08, threshold 0.8, correct 2/25.
- `general/programming`: **failed**, actual 0.04, threshold 0.8, correct 1/25.
- `tool/valid_structured_calls`: **failed**, actual 0.0, threshold 0.9, correct 0/18.
- `tool/successful_task_completion`: **failed**, actual 0.0, threshold 0.85, correct 0/18.

## Best candidate and interpretation

Best evaluated candidate under the predeclared reporting order (formal categories passed, then tool completion, then mean formal accuracy): **adapted**. This is a comparative result, not a production qualification.
The acquired 135M model is a compact external fallback. It does not satisfy the requested primary-candidate acquisition goal, and its scores must not be represented as native Silverwing capability. Unified/regression results are diagnostic and are not used to alter formal thresholds.

## Candidate acquisition comparison

Primary Qwen3.5-2B, Qwen3-1.7B, SmolLM3-3B, LFM3-1.7B, and SmolLM2-1.7B remain metadata-only unless explicitly marked acquired in `SW-R06-FOUNDATION-ACQUISITION.md`. Missing candidates are not scored as zero and are not called neural failures.
