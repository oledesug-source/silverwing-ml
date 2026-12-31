"""SW-R10.2: generate the Kaggle GPU profiling notebook (kaggle/sw10_qwen_gpu_profile.ipynb).

The notebook is NOT executed by this sandbox (kaggle.com and huggingface.co are unreachable from here).
It runs on Kaggle under the user's own account and writes sw10_gpu_profile.json + manifest.json.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "sw10_qwen_gpu_profile.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    ast.parse(text.replace("!pip", "# pip").replace("%", "#"))  # shell/magic lines are commented for the check
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# SW-R10.2 — Qwen GPU profile (Kaggle)

**Status: written, not yet executed.** Run it under your own Kaggle account, with a GPU accelerator and **Internet ON**
(notebook settings). It does not use or ask for any Kaggle credential.

It produces two files in `/kaggle/working/`:
- `sw10_gpu_profile.json` — GPU, versions, timings, memory peaks, baseline result (if run);
- `manifest.json` — SHA-256 of every file in the model snapshot.

Return both files to the workspace (`incoming/kaggle-profile/`). Nothing here claims an acquisition or a qualification until
those files exist and pass the import check.

**Before running:** set `REVISION` in the parameters cell to the exact commit SHA shown on the model's Hugging Face page.
It is deliberately left as a placeholder and the notebook refuses to run with it unset.
"""),
    code('''# ---- parameters (edit only these) -------------------------------------------------
MODEL_ID = "Qwen/Qwen3.5-4B"          # primary candidate; set to "Qwen/Qwen3-4B" for the comparison run
REVISION = "<REVISION_SHA>"           # REQUIRED: 40-hex commit SHA from the model page
SEQ_LEN = 2048
RUN_BASELINE = False                  # True only after the benchmark file is attached as a Kaggle dataset
BENCH_PATH = "/kaggle/input/sw10-benchmark/math-v1.jsonl"   # optional; first 50 items used
BENCH_N = 50
OUT_DIR = "/kaggle/working"
assert len(REVISION) == 40 and all(c in "0123456789abcdef" for c in REVISION), "set REVISION to the 40-hex commit SHA"
print("model:", MODEL_ID, "revision:", REVISION)
'''),
    code('''import json, os, subprocess, time, hashlib
import torch
gpu = {"cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    gpu |= {"name": p.name, "total_memory_mb": p.total_memory // (1024 * 1024), "capability": list(torch.cuda.get_device_capability(0))}
    gpu["bf16_supported"] = torch.cuda.is_bf16_supported()
gpu["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.strip()
print(json.dumps(gpu, indent=1))
assert gpu["cuda_available"], "no CUDA GPU: enable a GPU accelerator in the notebook settings"
'''),
    code('''# Pinned candidates (PyPI, checked 2026-12-31). Kaggle images have torch preinstalled; do not reinstall torch.
!pip install -q "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.51.0" "safetensors==0.8.0" "huggingface_hub"
import importlib.metadata as md_
versions = {p: md_.version(p) for p in ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "huggingface_hub"]}
print(versions)
'''),
    code('''from huggingface_hub import snapshot_download
snap_dir = snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=f"{OUT_DIR}/snapshot")
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
files = []
for root, _, names in os.walk(snap_dir):
    for n in sorted(names):
        full = os.path.join(root, n)
        if ".cache" in full:
            continue
        files.append({"path": os.path.relpath(full, snap_dir), "bytes": os.path.getsize(full), "sha256": sha256(full)})
manifest = {"model_id": MODEL_ID, "revision": REVISION, "files": files,
            "total_bytes": sum(f["bytes"] for f in files)}
json.dump(manifest, open(f"{OUT_DIR}/manifest.json", "w"), indent=1)
print(len(files), "files,", round(manifest["total_bytes"] / 1e9, 2), "GB")
'''),
    code('''from transformers import AutoConfig, AutoTokenizer
cfg = AutoConfig.from_pretrained(snap_dir)
tok = AutoTokenizer.from_pretrained(snap_dir)
arch = {"architectures": getattr(cfg, "architectures", None), "model_type": cfg.model_type,
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None), "hidden_size": getattr(cfg, "hidden_size", None),
        "vocab_size": getattr(cfg, "vocab_size", None), "max_position_embeddings": getattr(cfg, "max_position_embeddings", None)}
print(arch)
'''),
    code('''import torch, time
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
# T4/P100 have no native bf16: compute in fp16 there, and record which dtype was used.
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype,
                         bnb_4bit_use_double_quant=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(snap_dir, quantization_config=bnb, device_map={"": 0}, dtype=compute_dtype)
load_s = time.time() - t0
mem = {"after_load_mb": torch.cuda.max_memory_allocated() // (1 << 20)}
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
ids = torch.randint(0, cfg.vocab_size, (1, SEQ_LEN), device="cuda:0")
torch.cuda.reset_peak_memory_stats(); t1 = time.time()
out = model(input_ids=ids, labels=ids)
out.loss.backward()
torch.cuda.synchronize(); fb_s = time.time() - t1
mem |= {"fwd_bwd_peak_mb": torch.cuda.max_memory_allocated() // (1 << 20), "fwd_bwd_seconds": round(fb_s, 2),
        "loss_random_tokens": round(float(out.loss), 4), "load_seconds": round(load_s, 1), "seq_len": SEQ_LEN,
        "compute_dtype": str(compute_dtype), "lora": "r=16 alpha=32 q,k,v,o"}
print(mem)
'''),
    code('''baseline = None
if RUN_BASELINE:
    import re
    items = [json.loads(l) for l in open(BENCH_PATH) if l.strip()][:BENCH_N]
    model.eval(); correct = parsed = 0
    for it in items:
        prompt = it.get("question") or it.get("problem")
        gold = str(it.get("answer", "")).strip()
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False)
        reply = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        nums = re.findall(r"-?\\d+(?:\\.\\d+)?", reply)
        if nums:
            parsed += 1
            correct += int(nums[-1] == gold)
    baseline = {"n": len(items), "parsed": parsed, "exact_match_last_number": correct,
                "decoding": "greedy, max_new_tokens 256", "template": "tokenizer chat template",
                "note": "zero-shot; parse rule = last number in reply; benchmark not checked for contamination here"}
    print(baseline)
'''),
    code('''result = {"schema": "sw10.2-kaggle-gpu-profile-v1", "model_id": MODEL_ID, "revision": REVISION,
          "gpu": gpu, "versions": versions, "architecture": arch, "memory_profile": mem,
          "baseline_zero_shot": baseline, "manifest_files": len(files),
          "status": "executed-on-kaggle"}
json.dump(result, open(f"{OUT_DIR}/sw10_gpu_profile.json", "w"), indent=1)
print("wrote", f"{OUT_DIR}/sw10_gpu_profile.json", "and manifest.json")
'''),
    md("""## After running
Download `sw10_gpu_profile.json` and `manifest.json` from the notebook output and place them in the workspace under
`incoming/kaggle-profile/`. Then say so in chat. I will verify the hashes against the import tool and update the gate.

Kaggle GPU quotas are limited per week. Keep `RUN_BASELINE = False` for the first run to conserve quota.
"""),
]

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), "cells:", len(CELLS))


if __name__ == "__main__":
    main()
