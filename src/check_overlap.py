"""Fail if any caller sentence in the hand-written twin test also appears in training data."""
import json, re
from pathlib import Path
D = Path(__file__).resolve().parents[1]/"data"
def sents(name):
    out = set()
    for l in open(D/f"{name}.jsonl", encoding="utf-8"):
        for t in re.findall(r"^Caller: (.*)$", json.loads(l)["prompt"], re.M):
            out |= {s.strip().lower() for s in re.split(r"(?<=[.?!])\s+", t) if len(s.split()) > 4}
    return out
shared = (sents("test_twins") | sents("test_twins_extra")) & (sents("train") | sents("train_twins") | sents("val_twins"))
print("shared caller sentences (5+ words):", len(shared), sorted(shared)[:5]); raise SystemExit(bool(shared))
