"""Confirm a LoRA adapter is really applied. PEFT can skip mismatched weights with only a warning."""
import sys
import torch
from safetensors import safe_open
from eval_llm import load, load_model, score

tok, model = load_model("Qwen/Qwen3.5-2B", sys.argv[1])
with safe_open(sys.argv[1] + "/adapter_model.safetensors", "pt") as f:
    saved = [k for k in f.keys() if "lora_B" in k]
loaded = {n: p for n, p in model.named_parameters() if "lora_B" in n}
active = sum(bool(p.abs().sum() > 0) for p in loaded.values())
print(f"LoRA layers: {len(saved)} saved, {len(loaded)} in the model, {active} with non-zero weights")
assert saved and active == len(saved) == len(loaded), "adapter weights were not fully loaded"
rows = load("val_twins")[:16]  # validation rows only, never test rows
on = score(tok, model, rows, 4)
with model.disable_adapter():
    off = score(tok, model, rows, 4)
change = max(abs(a - b) for a, b in zip(on, off)); print("largest score change from the adapter:", round(change, 3))
assert change > 0.01, "the adapter makes no difference"
