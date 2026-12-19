"""Choose the run to release using validation data only. Test results are never read here.

Rule, fixed before run 2 was scored: highest mean of the AUC on public validation calls and on twin validation calls.
"""
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[1]/"results"
RUNS = {"base_qwen3.5_2b": "untouched base", "scamsentry_2b": "run 1", "scamsentry_2b_run2": "run 2"}

def val_auc(name):
    rows = json.loads((R/f"{name}_val_scores.json").read_text())
    auc = lambda twins: roc_auc_score(*zip(*[(r["label"], r["score"]) for r in rows if r["call_id"].startswith("made-") == twins]))
    public, twin = auc(False), auc(True)
    return dict(public=round(public, 4), twins=round(twin, 4), mean=round((public + twin) / 2, 4))

if __name__ == "__main__":
    found = {n: val_auc(n) for n in RUNS if (R/f"{n}_val_scores.json").exists()}
    trained = [n for n in found if n != "base_qwen3.5_2b"]
    best = max(trained, key=lambda n: found[n]["mean"])
    out = dict(rule="highest mean of public and twin validation AUC", validation_auc=found, selected=best,
               beats_base_on_validation=found[best]["mean"] > found["base_qwen3.5_2b"]["mean"])
    (R/"selection.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
