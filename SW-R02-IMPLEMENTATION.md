# SW-R02 — Exact Execution, Compact Training, and Evidence

**Date:** 2026-12-30

**Branch:** `arena/052e533b-silverwing-ml`

**Status:** experimental implementation complete; native capability and production qualification are not claimed.

## Scope

SW-R02 adds a separately versioned mathematical corpus release, real computational engines, a compact Decoder-v2-family CPU training path initialized from newly created weights, reusable native/tool benchmarks, and checkpoint/config/data provenance. The preserved `experiments/raw-math/` and `experiments/corpus/` trees were not modified. Historical neural weights were not recovered or substituted.

## Implemented components

| Area | Implementation and boundary |
|---|---|
| Exact mathematics | Whitelisted mathematical AST parsing followed by SymPy; no Python `eval`. Percentages use `Fraction`, polynomial integration preserves exact rational coefficients, and unsupported inputs fail explicitly. Decimal/scientific literals are converted from source text rather than binary floats. |
| Corrected corpus | `experiments/swr02/math-corrected-raw/` and `experiments/swr02/math-corrected-corpus/` are separate SW-R02-owned outputs. Question text is unchanged; 909 defective answer keys were corrected in 395 documents. |
| Computational engines | NumPy/SciPy scientific operations, Qiskit local statevector simulation, descriptive statistics/tests, temporary SQLite with read-only queries, path-confined files, namespace-bound Python subprocesses, allowlisted HTTPS, and local hardware probes. |
| Compact model | `configs/swr02_model.yaml`: two Decoder-v2-family layers, 128 embedding width, 128-token blocks, 16,384-token vocabulary, 2,392,704 parameters. |
| Training | `configs/swr02_training.yaml`: CPU, seed 42, 240 steps, batch size 2, block size 128. The run loads `experiments/checkpoints/swr02-initial/initial.pt` with strict model/tokenizer/dataset provenance. |
| Benchmarks | `benchmarks/swr02/native-math.jsonl` and `capabilities.jsonl`; native generation, fixture-directed tool execution, and direct engine conformance are separate evidence classes. |
| Operations | Reproducible scripts for data preparation, subset creation, initialization, training, full validation, benchmarks, conformance, hardware qualification, independent verification, and status/validation workflows. |

## Execution boundaries

- Code execution uses Linux user/network/mount/PID namespaces when available and resource limits. It explicitly reports `filesystem_isolation: false`; it is not a filesystem chroot or a security sandbox certification. Do not place credentials in the execution environment.
- Quantum results are local Qiskit `Statevector` simulations, not QPU or cloud execution.
- Internet results are observations from an allowlisted HTTPS client, not training data or neural capability evidence. Redirect destinations are validated against the same allowlist.
- File operations are confined to a caller-owned root; database queries are read-only and the default database is temporary.
- No accelerator, Diah integration, production deployment, or historical checkpoint recovery is claimed.

## Evidence map

- Machine-readable summary: `SW-R02-EVALUATION.json`
- Completion decision and limitations: `SW-R02-COMPLETION-GATE.json`
- Dataset details: `SW-R02-DATASET-PROVENANCE.md`
- Training details: `SW-R02-TRAINING-PROVENANCE.md`
- Benchmark/engine details: `SW-R02-CAPABILITY-EVIDENCE.md`
- Commands: `SW-R02-OPERATIONS.md`
- Raw evidence: `experiments/eval/swr02-*.json` and checkpoint JSON sidecars are committed for auditability; large derived corpora and `.pt` checkpoints remain ignored, with hashes registered in `experiments/README.md`.
