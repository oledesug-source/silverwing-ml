#!/usr/bin/env python3
"""Generate SW-R06 reports strictly from executed evidence files."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/swr06_protocol.json"


def load(path: str | Path) -> Any:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write(path: str | Path, value: Any) -> None:
    path = ROOT / path
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def markdown(path: str | Path, text: str) -> None:
    (ROOT / path).write_text(text.rstrip() + "\n", encoding="utf-8")


def sha(path: str | Path) -> str | None:
    path = ROOT / path
    if not path.exists():
        return None
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation(label: str, set_name: str) -> dict[str, Any] | None:
    return load(ROOT / f"experiments/eval/swr06-{label}-{set_name}.json")


def all_sets(label: str, protocol: dict[str, Any]) -> bool:
    return all(evaluation(label, name) is not None for name in protocol["benchmark"]["sets"])


def failures(label: str, protocol: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for set_name, threshold_key in (("math", "math"), ("general", "general")):
        evaluated = evaluation(label, set_name)
        for category, threshold in protocol["thresholds"][threshold_key].items():
            if evaluated is None or category not in evaluated.get("categories", {}):
                result.append({"set": set_name, "category": category, "status": "not_evaluated", "threshold": threshold})
                continue
            actual = evaluated["categories"][category]["accuracy"]
            if actual < threshold:
                result.append({"set": set_name, "category": category, "status": "failed", "actual": actual, "threshold": threshold, "correct": evaluated["categories"][category]["correct"], "n": evaluated["categories"][category]["n"]})
    tool = evaluation(label, "tool")
    if tool is None:
        result.extend([
            {"set": "tool", "category": "valid_structured_calls", "status": "not_evaluated", "threshold": protocol["thresholds"]["tool"]["valid_structured_calls"]},
            {"set": "tool", "category": "successful_task_completion", "status": "not_evaluated", "threshold": protocol["thresholds"]["tool"]["successful_task_completion"]},
        ])
    else:
        for category, key in (("valid_structured_calls", "valid_structured_call_rate"), ("successful_task_completion", "successful_task_completion_rate")):
            actual = tool["metrics"][key]
            threshold = protocol["thresholds"]["tool"][category]
            if actual is None or tool["metrics"].get("n") != protocol["benchmark"]["sets"]["tool"]["items"]:
                result.append({"set": "tool", "category": category, "status": "not_evaluated", "threshold": threshold})
            elif actual < threshold:
                result.append({"set": "tool", "category": category, "status": "failed", "actual": actual, "threshold": threshold, "correct": tool["metrics"]["successful_task_completion"] if category == "successful_task_completion" else tool["metrics"]["valid_structured_calls"], "n": tool["metrics"]["n"]})
    return result


def capability(label: str, protocol: dict[str, Any]) -> dict[str, Any]:
    failed = failures(label, protocol)
    formal = [row for row in failed if row["set"] in {"math", "general"}]
    total = len(protocol["thresholds"]["math"]) + len(protocol["thresholds"]["general"])
    # ``formal`` contains both failed and not-evaluated categories.  Missing
    # evidence must never increase the passed count or win the comparison.
    passed = total - len(formal)
    tool = evaluation(label, "tool")
    return {
        "model": label, "formal_categories_passed": passed, "formal_categories_total": total,
        "native_capability_qualified": not formal and all_sets(label, protocol),
        "tool_capability_qualified": bool(
            tool
            and tool["metrics"].get("n") == protocol["benchmark"]["sets"]["tool"]["items"]
            and tool["metrics"].get("valid_structured_call_rate") is not None
            and tool["metrics"].get("successful_task_completion_rate") is not None
            and not [row for row in failed if row["set"] == "tool"]
        ),
        "failures": failed,
        "mean_formal_accuracy": _mean_formal_accuracy(label),
        "tool_completion_rate": tool["metrics"]["successful_task_completion_rate"] if tool else None,
    }


def _mean_formal_accuracy(label: str) -> float | None:
    values = []
    for set_name in ("math", "general"):
        result = evaluation(label, set_name)
        if result:
            values.extend(row["accuracy"] for row in result.get("categories", {}).values())
    return sum(values) / len(values) if values else None


def _best(capabilities: list[dict[str, Any]]) -> dict[str, Any] | None:
    # A candidate with no executed formal categories or tool outcomes is not
    # eligible to win merely because another candidate has missing evidence.
    eligible = [
        row for row in capabilities
        if row["formal_categories_passed"] > 0
        or row["tool_completion_rate"] is not None
        or row["mean_formal_accuracy"] is not None
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["formal_categories_passed"],
            row["tool_completion_rate"] if row["tool_completion_rate"] is not None else -1.0,
            row["mean_formal_accuracy"] if row["mean_formal_accuracy"] is not None else -1.0,
        ),
    )["model"]


def _metric_line(result: dict[str, Any] | None) -> str:
    if not result:
        return "not evaluated"
    m = result["metrics"]
    return f"{m['correct']}/{m['n']} correct ({m['accuracy']:.3%}); parsed {m['parsed']}/{m['n']}"


def capability_evidence(protocol: dict[str, Any], labels: list[str]) -> str:
    """Render a concise, evidence-bound capability summary."""
    lines = [
        "# SW-R06 — Capability Evidence", "",
        "## Status", "",
        "**Production readiness is false. No checkpoint is promoted.** Infrastructure, adaptation, and capability results are reported separately; missing evidence is never a neural-capability pass.", "",
        "Protocol `swr06-protocol-v1`; frozen scorer `swr05-independent-exact-v1`. The acquired model is an external pretrained foundation and the adapted checkpoint is a LoRA derivative, not native Silverwing pretraining.", "",
        "## Executed set metrics", "",
    ]
    for label in labels:
        lines += [f"### `{label}`", "", "| Set | Correct | Parsed | Failed items | Context failures | Valid calls | Executed calls |", "|---|---:|---:|---:|---:|---:|---:|"]
        for set_name in protocol["benchmark"]["sets"]:
            result = evaluation(label, set_name)
            if not result:
                lines.append(f"| `{set_name}` | not evaluated | not evaluated | — | — | — | — |")
                continue
            m = result["metrics"]
            lines.append(f"| `{set_name}` | {m['correct']}/{m['n']} | {m['parsed']}/{m['n']} | {m['failed_items']} | {m['context_failures']} | {m['valid_structured_calls']} | {m['tool_calls_executed']} |")
        lines.append("")
    lines += ["## Unchanged formal thresholds", ""]
    for label in labels:
        lines += [f"### `{label}`", "", "| Set / category | Required | Actual | Result |", "|---|---:|---:|---|"]
        for set_name, threshold_key in (("math", "math"), ("general", "general")):
            result = evaluation(label, set_name)
            for category, required in protocol["thresholds"][threshold_key].items():
                category_result = result.get("categories", {}).get(category) if result else None
                if category_result is None:
                    actual, status = "not evaluated", "not evaluated"
                else:
                    actual = f"{category_result['accuracy']:.4f} ({category_result['correct']}/{category_result['n']})"
                    status = "pass" if category_result["accuracy"] >= required else "fail"
                lines.append(f"| `{set_name}/{category}` | {required:.2f} | {actual} | {status} |")
        tool = evaluation(label, "tool")
        for category, rate_key in (("valid_structured_calls", "valid_structured_call_rate"), ("successful_task_completion", "successful_task_completion_rate")):
            required = protocol["thresholds"]["tool"][category]
            if not tool or tool["metrics"].get(rate_key) is None:
                actual, status = "not evaluated", "not evaluated"
            else:
                actual_value = tool["metrics"][rate_key]
                actual = f"{actual_value:.4f}"
                status = "pass" if actual_value >= required else "fail"
            lines.append(f"| `tool/{category}` | {required:.2f} | {actual} | {status} |")
        lines.append("")
    lines += [
        "## Qualifications and reproduction", "",
        "- The unadapted baseline used direct GGUF; the adapted checkpoint used Transformers native GGUF with LoRA. Single-prompt parity does not establish broad tensor/logprob equivalence, so cross-runtime comparison is observational.",
        "- Unified-diagnostic and regression sets are retained as diagnostics; they do not retroactively change formal thresholds.",
        "- Exact-overlap auditing is preserved, but semantic contamination independence and production filesystem isolation remain unqualified.",
        "- Raw generations, per-item scores, hashes, and tool audit logs are under `experiments/eval/`; machine-readable gates are `SW-R06-BASELINE-EVALUATION.json`, `SW-R06-TOOL-USE-RESULTS.json`, and `SW-R06-COMPLETION-GATE.json`.",
        "- Reproduce with `PYTHONPATH=. .venv/bin/python scripts/swr06_evaluate.py --model gguf-base`, the adapted command in `configs/swr06_runtime.yaml`, then `scripts/swr06_make_reports.py` and `scripts/swr06_verify.py`.", "",
        "**Native and tool capability results are determined by the thresholds above. Production promotion remains blocked.**",
    ]
    return "\n".join(lines)


def main() -> int:
    protocol = load(PROTOCOL_PATH)
    registry = load(ROOT / "configs/swr06_candidates.json")
    runtime = load(ROOT / "experiments/eval/swr06-runtime-qualification.json")
    training = load(ROOT / "experiments/eval/swr06-adapted-training-report.json")
    integrity = load(ROOT / "SW-R06-CHECKPOINT-INTEGRITY.json")
    security_by_model = {
        label: load(ROOT / f"experiments/eval/swr06-{label}-security.json")
        for label in ("gguf-base", "adapted")
    }
    security = security_by_model["gguf-base"] or security_by_model["adapted"]
    security_complete = all(row and row.get("passed") is True for row in security_by_model.values())
    labels = ["gguf-base", "adapted"]
    capabilities = [capability(label, protocol) for label in labels if any(evaluation(label, name) for name in protocol["benchmark"]["sets"])]
    best = _best(capabilities)
    baseline_results = {name: evaluation("gguf-base", name) for name in protocol["benchmark"]["sets"]}
    adapted_results = {name: evaluation("adapted", name) for name in protocol["benchmark"]["sets"]}
    baseline_cap = capability("gguf-base", protocol)
    adapted_cap = capability("adapted", protocol)

    # 1. Acquisition and provenance report.
    lines = [
        "# SW-R06 — Foundation Acquisition and Provenance", "",
        "## Outcome", "",
        "The requested primary and fallback candidates were investigated at metadata level. The primary `Qwen/Qwen3.5-2B` and its Bartowski Q4_K_M conversion were **not acquired or executed**. The Qwen3-1.7B fallback was also not downloaded. A different, explicitly recorded compact fallback, `HuggingFaceTB/SmolLM2-135M-Instruct` Q4_1 GGUF, was acquired through an inspected PyPI wheel, hash-verified, loaded, and executed. It is an external pretrained foundation, not native Silverwing.", "",
        "No remote, paid, or provider-hosted inference was used. Binary weights are ignored by Git; hashes and provenance are retained here.", "",
        "## Candidate inventory", "",
        "| Candidate | License / architecture | Artifact and provenance | Status |",
        "|---|---|---|---|",
    ]
    for candidate in registry["candidates"]:
        gguf = candidate.get("gguf_conversion", {})
        artifact = gguf.get("file", "official Transformers weights")
        if gguf.get("sha256"):
            artifact += f" (`{gguf['sha256']}`)"
        lines.append(f"| `{candidate['foundation']}` | {candidate.get('license', '')}; {candidate.get('architecture', {}).get('transformers', candidate.get('architecture', {}).get('model_type', ''))} | {artifact} | {candidate['status']} |")
    lines += [
        "", "## Primary candidate details", "",
        "- Official `Qwen/Qwen3.5-2B` revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; Apache-2.0; `Qwen3_5ForConditionalGeneration`; 2B parameters; 262,144-token context; image-text-to-text; EOS `<|im_end|>`; official reasoning, mathematics, coding, tool, and multimodal capabilities were investigated from the model card/configuration.",
        "- `bartowski/Qwen_Qwen3.5-2B-GGUF` revision `7d26695454df6de5fbcce2e58681e62dae06ce43` is a third-party quantization, **not an official Qwen release**. Its Q4_K_M metadata is 1,396,198,496 bytes with SHA-256 `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`. No binary was downloaded, so no hash verification or runtime claim is made.",
        "- Official `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; Apache-2.0; `Qwen3ForCausalLM`. The `ggml-org` Q4_K_M metadata and the GitHub release manifest agree on size/hash/source revision, but the binary download failed. The manifest's 2,048-token context conflicts with Hugging Face's 40,960-token metadata and is not treated as a runtime fact.",
        "- SmolLM3-3B, LFM3-1.7B, and SmolLM2-1.7B were investigated individually. SmolLM3 is Apache-2.0 with a 65,536-token configuration; LFM3 uses the custom LFM Open License v1.0 and requires a compatible hybrid-architecture runtime; neither was acquired. See `configs/swr06_candidates.json` for revisions and capability notes.", "",
        "## Acquired fallback identity", "",
        "- Foundation: `HuggingFaceTB/SmolLM2-135M-Instruct`, official revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, Apache-2.0, `LlamaForCausalLM`, 134,515,008 parameters, 8,192-token metadata context.",
        "- Conversion: `QuantFactory/SmolLM2-135M-Instruct-GGUF`, package-pinned revision `ab810cf68114990406fdf996510dd3d3c6adbdf5`, Q4_1, 98,362,432 bytes, SHA-256 `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53`.",
        "- Acquisition channel: inspected `llm-smollm2==0.1.2` wheel (SHA-256 `bcc81830d10ce7d9e76640cad826a4b79ed3e4547c78a0be5c4f2fb0e2448c70`), extracted the GGUF without installing the plugin, and matched the upstream size/hash. The original GGUF remains unchanged.", "",
        "## Source metadata", "",
        "- https://huggingface.co/api/models/Qwen/Qwen3.5-2B?blobs=true",
        "- https://huggingface.co/api/models/bartowski/Qwen_Qwen3.5-2B-GGUF?blobs=true",
        "- https://huggingface.co/api/models/Qwen/Qwen3-1.7B?blobs=true",
        "- https://huggingface.co/api/models/ggml-org/Qwen3-1.7B-GGUF?blobs=true",
        "- https://huggingface.co/api/models/QuantFactory/SmolLM2-135M-Instruct-GGUF?blobs=true",
        "- https://pypi.org/pypi/llm-smollm2/0.1.2/json", "",
        "Metadata verification is not binary verification except where the acquired GGUF hash is explicitly listed above.",
    ]
    markdown("SW-R06-FOUNDATION-ACQUISITION.md", "\n".join(lines))

    # 2. Runtime report.
    lines = ["# SW-R06 — Runtime Qualification", ""]
    if runtime:
        lines += [
            f"Runtime execution verified: **{runtime['runtime_execution_verified']}**. Production readiness: **false**.", "",
            f"Model SHA-256: `{runtime['model']['sha256']}`.",
            f"Runtime: llama-cpp-python {runtime['runtime']['llama_cpp_python']}; Transformers {runtime['runtime']['transformers']}; Torch {runtime['runtime']['torch']}.",
            f"Platform: {runtime['runtime']['platform']}.", "",
            "| Probe | Result | Evidence |", "|---|---|---|",
        ]
        for check in runtime["checks"]:
            lines.append(f"| `{check['name']}` | {'passed' if check['passed'] else 'failed'} | `experiments/eval/swr06-runtime-qualification.json` |")
        lines += [
            "", "## Raw execution example", "",
            "The direct GGUF adapter rendered the model's own chat template and generated a real response. The full rendered prompts, token IDs, finish reasons, and stream chunks are in `experiments/eval/swr06-runtime-qualification.json`.", "",
            "## Qualifications", "",
            "- SmolLM2's GGUF template has no thinking-mode control. Both `enable_thinking=True` and `False` were probed; identical renderings are recorded and thinking support is **not claimed**.",
            "- The execution context is capped at 2,048 tokens for this CPU qualification even though GGUF metadata declares 8,192. Over-context requests are rejected and recorded as configuration limits, not neural failures.",
            "- Streaming, output caps, repetition settings, EOS termination, restart/reload, and context enforcement are infrastructure checks, not intelligence thresholds.",
            "- No model was marked loaded merely because a file existed: the runtime JSON contains actual load and generation evidence.",
        ]
    else:
        lines.append("Runtime evidence is missing; execution is not qualified.")
    markdown("SW-R06-RUNTIME-QUALIFICATION.md", "\n".join(lines))

    # 3. Baseline evaluation JSON.
    baseline_payload = {
        "schema_version": "swr06-baseline-evaluation-v1",
        "model": "unadapted SmolLM2-135M-Instruct Q4_1 GGUF (external foundation)",
        "model_sha256": "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53",
        "protocol_sha256": sha(PROTOCOL_PATH), "sets": baseline_results,
        "capability": baseline_cap, "production_ready": False,
        "raw_evidence": {name: result["raw_generations"] for name, result in baseline_results.items() if result},
        "notes": "Unadapted external foundation executed through direct GGUF; scores are not native Silverwing results. Unified and regression sets are diagnostic evidence and do not have retroactive formal thresholds. The adapted checkpoint uses the Transformers native-GGUF LoRA path; single-prompt parity is not broad tensor/logprob equivalence, so cross-runtime comparisons are observational.",
    }
    write("SW-R06-BASELINE-EVALUATION.json", baseline_payload)

    # 4. Comparison report.
    lines = ["# SW-R06 — Model Comparison", "", "## Evaluated checkpoints", "", "| Checkpoint | Math | General | Unified diagnostic | Regression | Tool valid calls | Tool task completion | Formal category result |", "|---|---|---|---|---|---|---|---|"]
    for label, title in (("gguf-base", "Unadapted external GGUF"), ("adapted", "Silverwing-specific LoRA derivative")):
        values = []
        for set_name in ("math", "general", "unified-diagnostic", "regression"):
            values.append(_metric_line(evaluation(label, set_name)))
        tool = evaluation(label, "tool")
        values.extend([
            f"{tool['metrics']['valid_structured_call_rate']:.3%}" if tool else "not evaluated",
            f"{tool['metrics']['successful_task_completion_rate']:.3%}" if tool else "not evaluated",
            f"{capability(label, protocol)['formal_categories_passed']}/{capability(label, protocol)['formal_categories_total']} formal categories passed",
        ])
        lines.append(f"| {title} (`{label}`) | " + " | ".join(values) + " |")
    lines += [
        "", "## Runtime comparability", "",
        "The unadapted baseline was executed with direct llama.cpp GGUF inference. The adapted checkpoint was executed with Transformers' native GGUF loader plus LoRA. The runtime probe passed a single-prompt GGUF/HF parity check, but that is not broad tensor/logprob equivalence; these scores are observational and are not a controlled runtime ablation.", "",
        "## Exact failing categories", "",
    ]
    for label in labels:
        lines.append(f"### `{label}`")
        current = failures(label, protocol)
        if not current:
            lines.append("No formal threshold failure was observed; other production gates may still block promotion.")
        else:
            for row in current:
                if row["status"] == "not_evaluated":
                    lines.append(f"- `{row['set']}/{row['category']}`: **not evaluated** (threshold {row['threshold']}).")
                else:
                    lines.append(f"- `{row['set']}/{row['category']}`: **failed**, actual {row.get('actual')}, threshold {row['threshold']}, correct {row.get('correct')}/{row.get('n')}.")
        lines.append("")
    lines += [
        "## Best candidate and interpretation", "",
        f"Best evaluated candidate under the predeclared reporting order (formal categories passed, then tool completion, then mean formal accuracy): **{best or 'none'}**. This is a comparative result, not a production qualification.",
        "The acquired 135M model is a compact external fallback. It does not satisfy the requested primary-candidate acquisition goal, and its scores must not be represented as native Silverwing capability. Unified/regression results are diagnostic and are not used to alter formal thresholds.",
        "", "## Candidate acquisition comparison", "",
        "Primary Qwen3.5-2B, Qwen3-1.7B, SmolLM3-3B, LFM3-1.7B, and SmolLM2-1.7B remain metadata-only unless explicitly marked acquired in `SW-R06-FOUNDATION-ACQUISITION.md`. Missing candidates are not scored as zero and are not called neural failures.",
    ]
    markdown("SW-R06-MODEL-COMPARISON.md", "\n".join(lines))
    markdown("SW-R06-CAPABILITY-EVIDENCE.md", capability_evidence(protocol, labels))

    # 5. Adaptation report.
    lines = ["# SW-R06 — Silverwing-Specific Adaptation", ""]
    if training:
        config = training["config"]
        lines += [
            f"Status: **{training['status']}**. This is a LoRA derivative of an external foundation, not native Silverwing pretraining.", "",
            f"- Base GGUF: `{training['foundation']['path']}`; SHA-256 `{training['foundation']['sha256']}`; unchanged: **{training['foundation']['unchanged']}**.",
            f"- Adapter: `{training['adapter']['path']}`; SHA-256 `{training['adapter']['sha256']}`; bytes {training['adapter']['bytes']}.",
            f"- Method: {config['method']}, rank {config['rank']}, alpha {config['alpha']}, targets q_proj/v_proj in all 30 layers.",
            f"- Seed: {config['seed']}; fixed final step: {training['steps_done']}/{config['steps']}; learning rate {config['learning_rate']}; maximum sequence {config['max_sequence_tokens']}.",
            f"- Training data: `{config['training_data']}`; SHA-256 `{config['training_data_sha256']}`; split **train only**. Qualification answers were not used for optimization or checkpoint selection.",
            f"- Selected training IDs: {', '.join(config['selected_training_ids'])}.",
            f"- Duration: {training['duration_seconds']:.3f} seconds on CPU with 2 threads; peak RSS reported in the training report.",
            f"- Validation mean loss: {training['validation']['mean_loss']:.6f} over {len(training['validation']['records'])} preserved validation records; validation was not used for checkpoint selection.", "",
            "## Step evidence", "", "| Step | Training ID | Loss | Input tokens | Supervised tokens | Seconds |", "|---:|---|---:|---:|---:|---:|",
        ]
        for row in training["history"]:
            lines.append(f"| {row['step']} | `{row['training_id']}` | {row['loss']:.6f} | {row['input_tokens']} | {row['supervised_tokens']} | {row['seconds']:.3f} |")
        lines += [
            "", "## Checkpoint integrity and limitations", "",
            f"Independent artifact/reload checks: **{integrity['checks_passed'] if integrity else 0}/{integrity['checks_total'] if integrity else 0}** passed. See `SW-R06-CHECKPOINT-INTEGRITY.json` for reload generations and lineage.",
            "The checkpoint is an adapter plus the immutable hashed base GGUF; it is not a standalone full-weight native checkpoint. Training completion and reload integrity do not imply capability or production readiness.",
        ]
    else:
        lines.append("No completed adaptation report was found; adaptation is not qualified.")
    markdown("SW-R06-ADAPTATION-REPORT.md", "\n".join(lines))

    # 6. Tool-use results JSON.
    tool_payload: dict[str, Any] = {
        "schema_version": "swr06-tool-use-results-v1",
        "qualification_call_source": "model-generated requests only; fixed calls in security_selftest are infrastructure tests only",
        "thresholds": protocol["thresholds"]["tool"], "models": {},
        "security_gate": security, "security_gates_by_model": security_by_model, "production_ready": False,
    }
    for label in labels:
        result = evaluation(label, "tool")
        if not result:
            tool_payload["models"][label] = {"status": "not_evaluated"}
            continue
        raw_path = ROOT / result["raw_generations"]["path"]
        rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tool_payload["models"][label] = {
            "status": "evaluated", "metrics": result["metrics"], "categories": result["categories"],
            "raw_generations": result["raw_generations"], "audit_log": f"experiments/eval/swr06-{label}-tool-audit.jsonl",
            "items": [{
                "item_id": row["item_id"], "raw_output": row.get("raw_output"), "tool_calls": row.get("tool_calls", []),
                "valid_structured_call": row.get("tool_call_valid"), "correct_call": row.get("tool_call_correct"),
                "execution_attempted": row.get("tool_execution_attempted"), "executed": row.get("tool_executed"),
                "secure_denial": row.get("secure_denial"), "followup_raw_output": row.get("followup_raw_output"),
                "successful_task_completion": row.get("successful_task_completion"), "error": row.get("error"),
            } for row in rows],
        }
    write("SW-R06-TOOL-USE-RESULTS.json", tool_payload)

    # 7. Registry JSON (the integrity JSON was written by the integrity CLI).
    registry_payload = {
        "schema_version": "swr06-model-registry-v1", "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "previous_records_preserved": {"registry": "configs/swr05_registry.json", "registry_sha256": sha(ROOT / "configs/swr05_registry.json"), "overwrite": False},
        "models": {
            "native-silverwing-swr05-run1": {"class": "native_silverwing", "checkpoint": "experiments/checkpoints/swr05-compact-sft-run1/final.pt", "sha256": "f764929b87c196f3ae085c112f551cffbbbb3773849b57d3ea2c34d6e9d187f0", "status": "preserved_failed_capability", "production_ready": False},
            "native-silverwing-swr05-run2": {"class": "native_silverwing", "checkpoint": "experiments/checkpoints/swr05-compact-sft-run2/final.pt", "sha256": "85ef4d668ed5c32d119a68f662ebab24eee0ecd4efa44431296e5ffae9e647cb", "status": "preserved_failed_capability", "production_ready": False},
            "unadapted-smollm2-135m-q4_1": {"class": "unadapted_pretrained_foundation", "foundation": "HuggingFaceTB/SmolLM2-135M-Instruct", "artifact": "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf", "sha256": "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53", "runtime": "llama-cpp-python direct GGUF", "status": "loaded_executed_evaluated", "capability": baseline_cap, "production_ready": False},
            "silverwing-adapted-smollm2-lora-run1": {"class": "silverwing_adapted", "base_sha256": "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53", "adapter": training["adapter"] if training else None, "training_report": "experiments/eval/swr06-adapted-training-report.json", "runtime": "transformers-native-gguf with LoRA", "status": "adapted_evaluated" if training and all_sets("adapted", protocol) else "adaptation_or_evaluation_incomplete", "capability": adapted_cap, "production_ready": False},
        },
        "external_candidates": registry["candidates"], "production_models": [], "production_ready": False,
    }
    write("SW-R06-MODEL-REGISTRY.json", registry_payload)

    # 8. Compute report.
    eval_durations = [result["duration_seconds"] for result in list(baseline_results.values()) + list(adapted_results.values()) if result]
    lines = [
        "# SW-R06 — Compute and Operational Report", "",
        f"- Device: CPU only; CUDA unavailable. Platform: {platform.platform()}.",
        f"- CPU count visible to Python: {os.cpu_count()}; runtime threads: 2. Approximate memory: 3.8 GiB.",
        f"- Disk free at report generation: {shutil.disk_usage(ROOT).free / 1024**3:.2f} GiB.",
        f"- Baseline/adapted evaluation duration sum: {sum(eval_durations):.3f} seconds across completed set files.",
        f"- Adaptation duration: {training['duration_seconds']:.3f} seconds." if training else "- Adaptation duration: not available.",
        "- Runtime packages: llama-cpp-python 0.3.38, Transformers 4.57.6, Torch 2.5.1+cu124 (CPU execution), GGUF 0.19.0, Accelerate 1.2.1.",
        "- No CUDA, remote inference, paid infrastructure, or external provider was used.",
        "- Large GGUF/adapter binaries and the virtual environment are outside Git. Raw JSON/JSONL evidence is retained with hashes.",
        "- Download attempts to Hugging Face and GitHub release assets failed at the network/SSL/EOF layer; no proxy, mirror, remote executor, or provider-control bypass was used.",
        "- The optional Accelerate installation initially attempted an unsuitable Torch/CUDA dependency upgrade and ran out of disk. It was stopped; the cache was purged and the CPU Torch/GGUF runtime was rechecked. Only a no-dependency Accelerate compatibility install was subsequently used.",
        "", "## Operational limits", "",
        "The 2,048-token evaluation context and 2 CPU threads are qualification constraints, not claims about the models' native maximum context. Larger candidates remain unqualified until an authorized artifact and compatible runtime are available. Production filesystem/process isolation remains a separate gate; the restricted evaluation namespace is not a production security certification.",
    ]
    markdown("SW-R06-COMPUTE-REPORT.md", "\n".join(lines))

    # 9. Completion gate JSON.
    baseline_complete = all_sets("gguf-base", protocol)
    adapted_complete = all_sets("adapted", protocol)
    verification = load(ROOT / "SW-R06-INDEPENDENT-VERIFICATION.json")
    test_log = ROOT / "experiments/eval/swr06-pytest-final.log"
    test_text = test_log.read_text(encoding="utf-8") if test_log.exists() else ""
    test_match = re.search(r"(\d+) passed", test_text)
    test_passed = bool(test_match and int(test_match.group(1)) > 0 and not re.search(r"\b[1-9]\d* failed\b", test_text))
    checks = [
        {"id": "pretrained_acquisition_and_load", "status": "passed" if runtime and runtime.get("runtime_execution_verified") else "failed", "detail": "Actual hashed GGUF loaded and generated responses; primary candidates remain unacquired.", "evidence": ["configs/swr06_candidates.json", "experiments/eval/swr06-runtime-qualification.json"]},
        {"id": "runtime_protocol", "status": "passed" if runtime and runtime.get("runtime_execution_verified") else "failed", "detail": "Template, streaming, limits, repetition configuration, termination, restart/reload, and context probes retained; thinking support is not claimed.", "evidence": ["experiments/eval/swr06-runtime-qualification.json"]},
        {"id": "baseline_evaluation_execution", "status": "passed" if baseline_complete else "failed", "detail": "All frozen baseline sets and raw generations are present." if baseline_complete else "One or more baseline sets are missing.", "evidence": [f"experiments/eval/swr06-gguf-base-{name}.json" for name in protocol["benchmark"]["sets"]]},
        {"id": "adaptation_execution", "status": "passed" if training and integrity and integrity.get("all_checks_passed") else "failed", "detail": "Fixed-seed LoRA training and independent adapter reload/integrity checks." if training and integrity and integrity.get("all_checks_passed") else "Adaptation or integrity evidence is incomplete.", "evidence": ["experiments/eval/swr06-adapted-training-report.json", "SW-R06-CHECKPOINT-INTEGRITY.json"]},
        {"id": "adapted_evaluation_execution", "status": "passed" if adapted_complete else "failed", "detail": "All frozen adapted sets and raw generations are present." if adapted_complete else "One or more adapted sets are missing.", "evidence": [f"experiments/eval/swr06-adapted-{name}.json" for name in protocol["benchmark"]["sets"]]},
        {"id": "baseline_native_capability", "status": "passed" if baseline_cap["native_capability_qualified"] else "failed", "detail": f"{baseline_cap['formal_categories_passed']}/{baseline_cap['formal_categories_total']} formal categories passed; exact failures are in SW-R06-MODEL-COMPARISON.md.", "evidence": ["SW-R06-BASELINE-EVALUATION.json"]},
        {"id": "adapted_native_capability", "status": "passed" if adapted_cap["native_capability_qualified"] else "failed", "detail": f"{adapted_cap['formal_categories_passed']}/{adapted_cap['formal_categories_total']} formal categories passed; exact failures are in SW-R06-MODEL-COMPARISON.md.", "evidence": ["SW-R06-MODEL-COMPARISON.md"]},
        {"id": "baseline_tool_evidence", "status": "passed" if evaluation("gguf-base", "tool") else "failed", "detail": "Baseline model-generated tool requests and separate valid-call/completion metrics retained.", "evidence": ["SW-R06-TOOL-USE-RESULTS.json"]},
        {"id": "adapted_tool_capability", "status": "passed" if adapted_cap["tool_capability_qualified"] else "failed", "detail": f"Valid-call rate {evaluation('adapted', 'tool')['metrics']['valid_structured_call_rate'] if evaluation('adapted', 'tool') else 'missing'}; task completion rate {evaluation('adapted', 'tool')['metrics']['successful_task_completion_rate'] if evaluation('adapted', 'tool') else 'missing'}.", "evidence": ["SW-R06-TOOL-USE-RESULTS.json"]},
        {"id": "restricted_tool_engine_security", "status": "passed" if security_complete else "failed", "detail": "Namespace, audit-hook, resource-limit, adversarial file/process/network tests passed for both evaluated models; fixed calls are infrastructure evidence only." if security_complete else "A security self-test failed or is missing; Python execution must remain disabled for the affected model.", "evidence": ["foundation/swr06/execution.py", "experiments/eval/swr06-gguf-base-security.json", "experiments/eval/swr06-adapted-security.json"]},
        {"id": "checkpoint_integrity", "status": "passed" if integrity and integrity.get("all_checks_passed") else "failed", "detail": "Original base unchanged, adapter lineage nonzero, training split bound, and reload deterministic.", "evidence": ["SW-R06-CHECKPOINT-INTEGRITY.json"]},
        {"id": "independent_verification", "status": "passed" if verification and verification.get("all_checks_passed") else "pending", "detail": "Independent hashes and native rescoring." if verification and verification.get("all_checks_passed") else "Run scripts/swr06_verify.py after report generation.", "evidence": ["SW-R06-INDEPENDENT-VERIFICATION.json"]},
        {"id": "full_test_suite", "status": "passed" if test_passed else "pending", "detail": f"Integration and regression test log: {test_match.group(1) + ' passed' if test_match else 'no passing pytest summary'}.", "evidence": ["experiments/eval/swr06-pytest-final.log"]},
        {"id": "semantic_contamination_independence", "status": "blocked", "detail": "Prior exact-overlap audit is preserved; heuristic review does not prove semantic independence.", "evidence": ["benchmarks/swr05/contamination-audit.json"]},
        {"id": "production_filesystem_isolation", "status": "blocked", "detail": "Restricted evaluation namespace passed self-tests, but no production deployment isolation is claimed.", "evidence": ["foundation/swr06/execution.py"]},
        {"id": "production_promotion", "status": "blocked", "detail": "Capability, acquisition, semantic-independence, and production-isolation conditions are not all satisfied.", "evidence": ["SW-R06-MODEL-REGISTRY.json"]},
    ]
    evidence_complete = bool(
        baseline_complete and adapted_complete
        and integrity and integrity.get("all_checks_passed")
        and verification and verification.get("all_checks_passed")
        and test_passed and security_complete
    )
    gate = {
        "schema_version": "swr06-completion-gate-v1", "assessment": "SW-R06 pretrained foundation acquisition, execution, adaptation, and independent qualification",
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "checks": checks,
        "overall_gate": {
            "status": "completed_with_failed_capability_gates" if evidence_complete else "incomplete",
            "evidence_infrastructure": "passed" if evidence_complete else "incomplete",
            "native_capability": "passed" if baseline_cap["native_capability_qualified"] and adapted_cap["native_capability_qualified"] else "failed",
            "tool_model_capability": "passed" if adapted_cap["tool_capability_qualified"] else "failed",
            "pretrained_candidates": "partial: SmolLM2-135M acquired; requested primary/fallback not acquired",
            "semantic_contamination_independence": "unqualified", "production_filesystem_isolation": "unqualified",
            "production_ready": False,
            "best_candidate": best,
            "comparison_control": "observational_not_runtime_controlled",
            "exact_failures": {"baseline": baseline_cap["failures"], "adapted": adapted_cap["failures"]},
            "reason": "Actual pretrained execution and adaptation evidence are reported separately from capability. No checkpoint is promoted unless every predefined threshold and production condition passes.",
        },
        "required_followup": "Acquire the requested primary or fallback through an authorized channel with binary hash verification and a compatible runtime; improve native answer generation and model-generated structured tool calls; rerun the unchanged frozen sets and security/adaptation gates. For a controlled runtime ablation, also evaluate the unadapted checkpoint through the same Transformers native-GGUF path as the adapter. Do not provision paid or remote compute without explicit approval.",
        "production_models": [], "production_ready": False,
    }
    write("SW-R06-COMPLETION-GATE.json", gate)
    print(json.dumps({"best_candidate": best, "baseline_complete": baseline_complete, "adapted_complete": adapted_complete, "production_ready": False}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
