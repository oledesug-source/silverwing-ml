# SW-R07.2 foundation decision — deferred

## Decision

**No capability-based foundation decision is supported by the available evidence.** The requested Diah/Qwen3 1.7B model was not recovered, loaded, or executed. There are no unadapted/native/tool-assisted results and no integration or production qualification evidence.

Accordingly:

- foundation selection: `deferred_no_capability_evidence`;
- capability qualified: `false`;
- production ready: `false`;
- checkpoint promoted: `false`;
- development-only registration: none created.

This blocked SW-R07.2 investigation does not satisfy or replace the separate SW-R07.1 objective of acquiring official `Qwen/Qwen3.5-4B`, obtaining real GPU baseline/adaptation evidence, and qualifying a Silverwing-specific foundation. That objective remains active and blocked on authorised compute and compatible runtime access.

A later decision must use verified model provenance, matched Track A/B/C raw generations and scores, independent benchmark review, tool/security evidence where applicable, and explicit resource qualification. Configuration or an alias alone is insufficient.
