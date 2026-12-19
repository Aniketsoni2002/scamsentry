"""Rename AutoScientist's adapter weights so they fit the text-only Qwen3.5 model.

AutoScientist trains the image-and-text model, whose text layers sit under `language_model`. The text-only model
has no such level, and PEFT would silently leave every LoRA layer at zero. Weight values are not changed.
"""
import json, shutil, sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
with safe_open(src/"adapter_model.safetensors", "pt") as f:
    old = {k: f.get_tensor(k) for k in f.keys()}
print("example name before:", next(iter(old)))
new = {k.replace(".language_model.", "."): v for k, v in old.items()}
assert len(new) == len(old), "two weights ended up with the same name"
assert not any("visual" in k for k in new), "unexpected image weights"
out.mkdir(parents=True, exist_ok=True)
save_file(new, out/"adapter_model.safetensors", metadata={"format": "pt"})
cfg = json.loads((src/"adapter_config.json").read_text())
cfg.update(base_model_name_or_path="Qwen/Qwen3.5-2B", exclude_modules=None)
(out/"adapter_config.json").write_text(json.dumps(cfg, indent=2))
for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
    shutil.copy(src/name, out/name)
print("example name after: ", next(iter(new)), "|", len(new), "weights")
