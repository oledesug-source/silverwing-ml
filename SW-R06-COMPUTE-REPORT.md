# SW-R06 — Compute and Operational Report

- Device: CPU only; CUDA unavailable. Platform: Linux-6.1.158+-x86_64-with-glibc2.36.
- CPU count visible to Python: 2; runtime threads: 2. Approximate memory: 3.8 GiB.
- Disk free at report generation: 6.17 GiB.
- Baseline/adapted evaluation duration sum: 2694.679 seconds across completed set files.
- Adaptation duration: 18.144 seconds.
- Runtime packages: llama-cpp-python 0.3.38, Transformers 4.57.6, Torch 2.5.1+cu124 (CPU execution), GGUF 0.19.0, Accelerate 1.2.1.
- No CUDA, remote inference, paid infrastructure, or external provider was used.
- Large GGUF/adapter binaries and the virtual environment are outside Git. Raw JSON/JSONL evidence is retained with hashes.
- Download attempts to Hugging Face and GitHub release assets failed at the network/SSL/EOF layer; no proxy, mirror, remote executor, or provider-control bypass was used.
- The optional Accelerate installation initially attempted an unsuitable Torch/CUDA dependency upgrade and ran out of disk. It was stopped; the cache was purged and the CPU Torch/GGUF runtime was rechecked. Only a no-dependency Accelerate compatibility install was subsequently used.

## Operational limits

The 2,048-token evaluation context and 2 CPU threads are qualification constraints, not claims about the models' native maximum context. Larger candidates remain unqualified until an authorized artifact and compatible runtime are available. Production filesystem/process isolation remains a separate gate; the restricted evaluation namespace is not a production security certification.
