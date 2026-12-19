"""Merge public calls, scam twins and Adaptive Data calls (if present), dropping every training row whose prompt also occurs in held-out data.

Stock openings ("Hello, is this John?") recur across calls, so call-level splitting alone does not stop
exact prompt overlap. Held-out files are never changed; only training rows are removed.
"""
import collections, json, random
from pathlib import Path
D = Path(__file__).resolve().parents[1]/"data"
HELD = ("val", "val_twins", "test_twins", "test_twins_extra", "test_seen_sources", "test_unseen_source", "test_real_youtube")
load = lambda n: [json.loads(l) for l in open(D/f"{n}.jsonl", encoding="utf-8")]
key = lambda r: " ".join(r["prompt"].lower().split())
where = collections.defaultdict(set)
for n in HELD:
    for r in load(n):
        where[key(r)].add(n)
final, dropped, turns = [], collections.Counter(), collections.Counter()
PARTS = ["train", "train_twins"] + (["invented"] if (D/"invented.jsonl").exists() else [])
for part in PARTS:
    for r in load(part):
        if key(r) in where:
            for n in where[key(r)]:
                dropped[f"{part} -> {n}"] += 1
            turns[r["turn"]] += 1
        else:
            final.append(dict(r, part=part))
assert not any(key(r) in where for r in final)
assert all(json.loads(r["completion"])["verdict"] == ("SCAM" if r["label"] else "SAFE") for r in final)
random.Random(42).shuffle(final)
for name, pick in (("train_final", lambda r: r), ("scamsentry_train", lambda r: {k: r[k] for k in ("prompt", "completion")})):
    with open(D/f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(pick(r), ensure_ascii=False) + "\n" for r in final)
report = dict(kept=len(final), dropped=sum(turns.values()), overlaps=dict(dropped), dropped_by_turn=dict(turns),
              kept_by_part=dict(collections.Counter(r["part"] for r in final)), kept_by_label=dict(collections.Counter(r["label"] for r in final)))
(D/"merge_report.json").write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=1))
