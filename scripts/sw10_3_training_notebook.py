"""SW-R10.3: generate the bounded QLoRA SFT training notebook for Kaggle (kaggle/sw10_qwen_sft_bounded.ipynb).

Not executed by this sandbox. Runs under the user's Kaggle account with the dataset attached.
Refuses to run unless: REVISION is a 40-hex SHA, and the attached dataset files match the expected SHA-256 values
in configs/sw10/sft_family_qlora_v1.yaml. Writes sw10_3_train_report.json and manifest.json to /kaggle/working.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "sw10_qwen_sft_bounded.ipynb"
CFG = ROOT / "configs" / "sw10" / "sft_family_qlora_v1.yaml"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    checked = "\n".join(("# " + l) if l.lstrip().startswith(("!", "%")) else l for l in text.splitlines())
    ast.parse(checked)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def expected_hashes() -> dict:
    import yaml  # generator-only dependency
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))["training"]
    return cfg["dataset_expected_sha256"]


CELLS = [
    md("""# SW-R10.3 — bounded QLoRA SFT on the SFT-family pools (Kaggle)

**Status: written, not executed.** One run, one epoch, no hyperparameter search. Identity:
`sw10-r10.3-sft-family-qlora-qwen35-4b-v1` (see `configs/sw10/sft_family_qlora_v1.yaml`).

Before running:
1. Attach the Kaggle dataset `sw10-sft-family-v1` built from `datasets_local/sft_family/` (train.jsonl, validation.jsonl).
2. Set `REVISION` to the 40-hex commit SHA shown on the Hugging Face model page.
3. Use a GPU accelerator and Internet ON.

Outputs in `/kaggle/working/`: `sw10_3_train_report.json`, `manifest.json`, and `adapter/`.
Nothing here is a qualified checkpoint. The result is a validation measurement of this single adapter only.
"""),
    code(f'''# ---- parameters (edit only these) -------------------------------------------------
MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "<REVISION_SHA>"            # REQUIRED: 40-hex commit SHA from the model page
DATA_DIR = "/kaggle/input/sw10-sft-family-v1"
EXPECTED_SHA = {json.dumps(expected_hashes(), indent=4)}
SEQ_LEN = 2048
MICRO_BATCH = 4
GRAD_ACC = 4                           # effective 16 records per step
LR = 1e-4
MAX_STEPS = 466                        # ceil(7442 / 16): one epoch, hard cap
OUT_DIR = "/kaggle/working"
assert len(REVISION) == 40 and all(c in "0123456789abcdef" for c in REVISION), "set REVISION to the 40-hex commit SHA"
print("model:", MODEL_ID, "revision:", REVISION)
'''),
    code('''import hashlib, os
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
data_hashes = {s: sha256(os.path.join(DATA_DIR, f"{s}.jsonl")) for s in ("train", "validation")}
assert data_hashes == EXPECTED_SHA, f"dataset hash mismatch: {data_hashes}"
print("dataset hashes verified:", data_hashes)
'''),
    code('''import torch, json, subprocess
gpu = {"cuda_available": torch.cuda.is_available()}
assert gpu["cuda_available"], "no CUDA GPU: enable a GPU accelerator in the notebook settings"
p = torch.cuda.get_device_properties(0)
gpu |= {"name": p.name, "total_memory_mb": p.total_memory // (1024 * 1024), "bf16_supported": torch.cuda.is_bf16_supported()}
print(gpu)
'''),
    code('''# Pinned candidates. Do not reinstall torch.
!pip install -q "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.51.0" "safetensors==0.8.0" "huggingface_hub"
import importlib.metadata as md_
versions = {p: md_.version(p) for p in ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "huggingface_hub"]}
print(versions)
'''),
    code('''from huggingface_hub import snapshot_download
snap_dir = snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=f"{OUT_DIR}/snapshot")
files = []
for root, _, names in os.walk(snap_dir):
    for n in sorted(names):
        full = os.path.join(root, n)
        if ".cache" in full:
            continue
        files.append({"path": os.path.relpath(full, snap_dir), "bytes": os.path.getsize(full), "sha256": sha256(full)})
manifest = {"model_id": MODEL_ID, "revision": REVISION, "files": files, "total_bytes": sum(f["bytes"] for f in files)}
json.dump(manifest, open(f"{OUT_DIR}/manifest.json", "w"), indent=1)
print(len(files), "files,", round(manifest["total_bytes"] / 1e9, 2), "GB")
'''),
    code('''import json, random, math, time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
torch.manual_seed(1234); random.seed(1234)
tok = AutoTokenizer.from_pretrained(snap_dir)
def load(split):
    rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, f"{split}.jsonl"), encoding="utf-8") if l.strip()]
    out = []
    for r in rows:
        ids = tok(r["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append(ids[:SEQ_LEN])
    return out
train_ids, val_ids = load("train"), load("validation")
tok_counts = {"train_tokens": sum(map(len, train_ids)), "validation_tokens": sum(map(len, val_ids)),
              "train_records": len(train_ids), "validation_records": len(val_ids)}
print(tok_counts)
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype,
                         bnb_4bit_use_double_quant=True)
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
model = AutoModelForCausalLM.from_pretrained(snap_dir, quantization_config=bnb, device_map={"": 0}, dtype=compute_dtype)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
def batch(seqs):
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, :len(s)] = torch.tensor(s)
    return ids.cuda(), att.cuda(), lab.cuda()
@torch.no_grad()
def eval_loss():
    model.eval(); tot = n = 0.0
    for i in range(0, len(val_ids), MICRO_BATCH):
        ids, att, lab = batch(val_ids[i:i + MICRO_BATCH])
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        k = int((lab[:, 1:] != -100).sum()); tot += float(out.loss) * k; n += k
    model.train(); return tot / n
baseline_val_loss = eval_loss()
print("baseline validation loss (adapter at init = base):", round(baseline_val_loss, 4))
'''),
    code('''opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
model.train()
order = list(range(len(train_ids))); random.shuffle(order)
mb_per_step = GRAD_ACC
steps = min(MAX_STEPS, math.ceil(len(order) / (MICRO_BATCH * GRAD_ACC)))
log = []; t0 = time.time(); cursor = 0
torch.cuda.reset_peak_memory_stats()
for step in range(steps):
    step_loss = 0.0; step_tok = 0
    for _ in range(GRAD_ACC):
        if cursor >= len(order):
            break
        idx = order[cursor:cursor + MICRO_BATCH]; cursor += MICRO_BATCH
        ids, att, lab = batch([train_ids[i] for i in idx])
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        (out.loss / GRAD_ACC).backward()
        step_loss += float(out.loss); step_tok += 1
    opt.step(); opt.zero_grad(set_to_none=True)
    log.append(round(step_loss / max(step_tok, 1), 4))
    if step % 25 == 0 or step == steps - 1:
        print(f"step {step+1}/{steps} loss {log[-1]} elapsed {round(time.time()-t0)}s")
train_seconds = round(time.time() - t0, 1)
final_val_loss = eval_loss()
print("final validation loss:", round(final_val_loss, 4), "train steps:", steps)
'''),
    code('''adapter_dir = f"{OUT_DIR}/adapter"
model.save_pretrained(adapter_dir)
adapter_files = {n: sha256(os.path.join(adapter_dir, n)) for n in sorted(os.listdir(adapter_dir))}
report = {"schema": "sw10.3-bounded-sft-run-v1",
          "identity": "sw10-r10.3-sft-family-qlora-qwen35-4b-v1",
          "model_id": MODEL_ID, "revision": REVISION, "base_files_manifest": "manifest.json",
          "dataset": {"name": "sw10-r10.3-sft-family-v1", "sha256": data_hashes, "counts": tok_counts},
          "method": "qlora nf4, lora r=16 alpha=32 q,k,v,o, lr 1e-4 constant, adamw, 1 epoch",
          "steps": steps, "effective_batch_records": MICRO_BATCH * GRAD_ACC, "seq_len": SEQ_LEN,
          "baseline_validation_loss": round(baseline_val_loss, 4), "final_validation_loss": round(final_val_loss, 4),
          "train_loss_per_step": log, "train_seconds": train_seconds,
          "peak_memory_mb": torch.cuda.max_memory_allocated() // (1 << 20),
          "gpu": gpu, "versions": versions, "adapter_files_sha256": adapter_files,
          "qualification": "NONE: validation loss of one adapter; no capability claim"}
json.dump(report, open(f"{OUT_DIR}/sw10_3_train_report.json", "w"), indent=1)
print("wrote sw10_3_train_report.json; adapter files:", list(adapter_files))
'''),
    md("""## After running
Download `sw10_3_train_report.json`, `manifest.json`, and the `adapter/` folder from the output. Return them to the workspace
under `incoming/kaggle-sft/`. The import check verifies hashes. No result counts as qualified until a separate eval runs.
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
