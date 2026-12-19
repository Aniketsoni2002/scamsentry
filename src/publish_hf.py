"""Assemble the Hugging Face release folder; upload only with --publish.

Refuses to build a release without trained weights and their evaluation results.
"""
import argparse, json, shutil, sys
from pathlib import Path
from report import TESTS, table, MODELS

ROOT = Path(__file__).resolve().parents[1]
CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
language: [en]
tags: [scam-detection, fraud, safety, lora, adaption, autoscientist]
---
# ScamSentry

ScamSentry reads a phone call turn by turn and warns about a scam **while the call is still going on**.
It is a LoRA adapter for Qwen3.5-2B, trained with Adaption's AutoScientist.

Code, data and training steps: https://github.com/Aniketsoni2002/scamsentry

## Results

| Test | Original Qwen3.5-2B | ScamSentry |
|---|---|---|
| Real YouTube scam calls caught | 11 of 20 | **18 of 20** |
| Held-out calls: scams caught | 135 of 152 | **152 of 152** |
| Held-out calls: genuine calls wrongly flagged | 7 of 196 | **2 of 196** |
| Unseen source: scams caught | 58 of 62 | **62 of 62** |
| Unseen source: genuine calls wrongly flagged | **24 of 400** | 95 of 400 |
| Scam twins: caught / wrongly flagged | **11 of 11 / 4 of 11** | 10 of 11 / 7 of 11 |
| Harder twins: caught / wrongly flagged | 10 of 12 / **1 of 12** | **11 of 12** / 2 of 12 |

**The trade-off:** training made the model catch more scams and warn sooner, but it raises more false alarms on unfamiliar
genuine calls. In the unseen source, 94 of its 95 false alarms are wrong-number calls. On the small scam-twin tests it
separates scam from genuine calls less well than the original model, even at equal false-alarm rates.

### Full tables

{tables}

Each model's alarm threshold is set the same way: at most 5% of genuine validation calls may raise an alarm.
ScamSentry's threshold is **{threshold:.4f}**. The twin tests have only 22 and 24 calls, so one call changes a rate by 8 to 9 points.

## Use

Use `load_model` and `score` from `src/eval_llm.py` in the repository. Risk is the probability of the verdict
`SCAM` against `SAFE` after the conversation so far. Compare it with the threshold above.

## Training

{rows:,} turn-by-turn rows, one AutoScientist iteration. This is the second of two runs, chosen on validation
data only. AutoScientist reported a win rate of {win:.2f} for its best iteration. A value
below 0.5 means its judge preferred the base model's written answers more often. The tables above measure scam detection
instead. The published weights were renamed to fit the text-only model; their values are unchanged. See the dataset card in the repository for sources and leakage controls.

## Limits and responsible use

- It can miss scams and flag genuine callers. Use it as a second opinion, never as the only protection.
- Training calls are synthetic or written with AI help. Only 20 test calls are real, and all of them are scams.
- Tactic names were learned from keyword rules, not human labels.
- English only. Get consent where the law requires it before transcribing calls.
"""

FILES = {"scamsentry_2b": ("autoscientist_run.json", "scamsentry_text"), "scamsentry_2b_run2": ("autoscientist_run2.json", "scamsentry_run2_text")}

def build(out):
    name = json.loads((ROOT/"results"/"selection.json").read_text())["selected"]  # chosen on validation data
    run_file, folder = FILES[name]; adapter = ROOT/"checkpoints"/folder; print("releasing", name)
    need = [adapter/"adapter_config.json", adapter/"adapter_model.safetensors", ROOT/"results"/f"{name}.json", ROOT/"results"/"base_qwen3.5_2b.json"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        sys.exit("Release not built. Missing:\n  " + "\n  ".join(missing))
    results = {k: json.loads((ROOT/"results"/f"{k}.json").read_text()) for k, _ in MODELS if (ROOT/"results"/f"{k}.json").exists()}
    tables = "\n\n".join(f"**{title}**\n\n" + "\n".join(table(t, results)) for t, title in TESTS)
    run = json.loads((ROOT/"results"/run_file).read_text())
    shutil.rmtree(out, ignore_errors=True); shutil.copytree(adapter, out, ignore=shutil.ignore_patterns("trainer_state.json", "optimizer*", "*.tgz"))
    (out/"README.md").write_text(CARD.format(tables=tables, threshold=results[name]["threshold"], rows=run["rows"], win=run["best_win_rate"]), encoding="utf-8")
    shutil.copy(ROOT/"LICENSE", out/"LICENSE"); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="aniket4282/scamsentry-qwen3.5-2b")
    ap.add_argument("--publish", action="store_true"); a = ap.parse_args()
    out = build(ROOT/"checkpoints"/"hf_release"); print("built", sorted(p.name for p in out.iterdir()))
    if a.publish:
        from huggingface_hub import HfApi
        api = HfApi(); api.create_repo(a.repo, exist_ok=True); api.upload_folder(folder_path=out, repo_id=a.repo)
        print("https://huggingface.co/" + a.repo)
