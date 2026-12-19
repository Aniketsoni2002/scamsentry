"""Score a causal LM (optionally with a LoRA adapter) on the turn-by-turn test sets.

Risk = P(SCAM) / (P(SCAM) + P(SAFE)) for the verdict token, read from a single forward pass.
Base and fine-tuned models use the same prompt, scoring rule and threshold procedure.
"""
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # same built-in code for every model; set before importing transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics import evaluate, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("test_twins", "test_twins_extra", "test_real_youtube", "test_unseen_source", "test_seen_sources")
PREFIX = '{"verdict": "'

def load(name):
    return [json.loads(l) for l in open(ROOT/"data"/f"{name}.jsonl", encoding="utf-8")]

def load_model(name, adapter=None):
    tok = AutoTokenizer.from_pretrained(adapter or name, padding_side="left")
    tok.truncation_side = "left"  # keep the most recent turns if a call is too long
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if gpu else torch.float32,
                                                 device_map={"": "cuda" if gpu else "cpu"})  # load straight to the GPU, saving RAM
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()

def render(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False) + PREFIX

@torch.inference_mode()
def score(tok, model, rows, batch_size=8, max_length=2048):
    scam, safe = (tok.encode(w, add_special_tokens=False)[0] for w in ("SCAM", "SAFE"))
    assert scam != safe, "verdict words share a first token; the score would be meaningless"
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"])); out = [0.0] * len(rows)
    for s in range(0, len(order), batch_size):
        ids = order[s:s + batch_size]
        x = tok([render(tok, rows[i]["prompt"]) for i in ids], return_tensors="pt", padding=True,
                truncation=True, max_length=max_length, add_special_tokens=False).to(model.device)
        logits = model(**x, logits_to_keep=1).logits[:, -1].float()
        for i, p in zip(ids, torch.sigmoid(logits[:, scam] - logits[:, safe]).tolist()):
            out[i] = p
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 4.8e9:
            torch.cuda.empty_cache()  # stop cached blocks spilling into system RAM; scores are unaffected
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B"); ap.add_argument("--adapter")
    ap.add_argument("--name", required=True); ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    tok, model = load_model(a.model, a.adapter)
    def scores_for(name, rows):
        """Score a set once; an interrupted run resumes from the sets already saved."""
        path = ROOT/"results"/f"{a.name}_{name}_scores.json"
        if path.exists():
            saved = json.loads(path.read_text())
            assert [(r["call_id"], r["turn"]) for r in saved] == [(r["call_id"], r["turn"]) for r in rows], f"{path} is stale"
            return [r["score"] for r in saved]
        s = score(tok, model, rows, a.batch_size)
        path.write_text(json.dumps([dict(call_id=r["call_id"], turn=r["turn"], label=r["label"], score=v) for r, v in zip(rows, s)]))
        print("scored", name, len(rows), "rows", time.strftime("%H:%M:%S"), flush=True)
        return s
    val = load("val") + load("val_twins")
    th = pick_threshold(val, scores_for("val", val))
    res = dict(model=a.model, adapter=a.adapter, device=str(model.device), threshold=th, tests={})
    for n in TESTS:
        rows = load(n); res["tests"][n] = evaluate(rows, scores_for(n, rows), th)
        (ROOT/"results"/f"{a.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
