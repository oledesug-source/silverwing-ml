# SW-R02 — Benchmark and Engine Evidence

## Evidence classes are deliberately separate

| Evidence | Result | Meaning |
|---|---|---|
| Native math, `experiments/eval/swr02-native-raw.json` | 20 items; 0 parsed; 0 correct | Native checkpoint generations only. This is a failed native capability result, not a tool success. |
| Fixture-directed math tools, `experiments/eval/swr02-tool-math-raw.json` | 20/20 parsed and correct | Explicit benchmark-supplied MathEngine calls. Native diagnostics remain 0/20 correct. |
| Computational capabilities, `experiments/eval/swr02-capabilities-raw.json` | 16/16 parsed and correct | Explicit tool/engine fixture results, including scientific, quantum, statistics, code, database, file, internet, and hardware operations. Native diagnostics remain 0/16 correct. |
| Direct engine conformance, `experiments/eval/swr02-engine-conformance.json` | 14 checks; 0 failed; 1 constrained | Direct engine checks with independent expectations. No neural correctness credit is assigned. |
| Hardware, `experiments/eval/swr02-hardware.json` | `partially_qualified_cpu_only` | Bounded CPU probe passed; accelerator execution was externally constrained and was not performed. |

The 16 capability items include a real GitHub API observation (HTTP 200) and a blocked isolated-network probe. External service availability is not a model capability claim. Quantum evidence is local statevector simulation only. Code execution does not claim filesystem isolation.

## Raw evidence requirements

Every native or native-diagnostic item retains:

- prompt text and raw prompt token IDs;
- raw decoded generated text and visible generated text;
- raw generated token IDs;
- parsing and correctness results;
- native/tool/total per-item timings;
- checkpoint SHA-256 and model/tokenizer/dataset/run provenance in the run configuration.

Tool records additionally retain the explicit tool call, raw JSON output, parsed output, engine version, error status, and tool timing. The native diagnostic is labeled `diagnostic_only_not_tool_planner`; it is not the planner for the fixture-directed call.

The contamination report checks all 36 native and capability items against both original and corrected corpora with zero flagged items. See `experiments/eval/swr02-benchmark-contamination.json`.

## Qualification decision

The compact checkpoint improved full-validation loss from 9.663923042161125 to 4.705754429101944, but native math parsed/correct results were 0/20. Therefore the run is **not qualified for native mathematical capability claims or production deployment**. Tool and engine conformance results must not be used to override that native result.
