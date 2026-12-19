# ScamSentry

**Catch a phone scam during the call, not after it.**

Many scam detectors judge a finished transcript, when the money may already be gone. ScamSentry reads a call turn by
turn and gives a risk score after everything the caller says. It is a LoRA adapter for
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), built for the Adaptive Intelligence Challenge and trained with
Adaption's AutoScientist.

## The idea: scam twins

A simple word-count model scores almost perfectly on the public synthetic calls we used, because it recognises the
*topic*. Give it a real and a fake bank fraud alert that open the same way, and its performance drops sharply.

Scam twins are pairs of calls on the same topic where only the caller's behaviour differs. They make the model learn what
scammers **do**: ask for a code, a payment, screen access or secrecy.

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

We trained twice. The first run barely changed the model. The second, stronger run was chosen by a rule that uses validation
data only (`src/select_run.py`). Full tables are in [results/REPORT.md](results/REPORT.md), and the comparison at equal
false-alarm rates is in [results/OPERATING_POINTS.md](results/OPERATING_POINTS.md).

Model: [aniket4282/scamsentry-qwen3.5-2b](https://huggingface.co/aniket4282/scamsentry-qwen3.5-2b)

## Setup

```bash
git clone https://github.com/Aniketsoni2002/scamsentry
cd scamsentry
pip install -r requirements.txt
```

A GPU with 6 GB of memory is enough for evaluation with `--batch-size 4`. On an RTX 4050 laptop GPU, one risk score takes
about 95 ms (median of 40). Run every command from the repository folder.

## Evaluate

```bash
python src/baseline_tfidf.py
python src/eval_llm.py --name base_qwen3.5_2b --batch-size 4
python src/eval_llm.py --name scamsentry_2b_run2 --adapter PATH_OR_HUB_ID --batch-size 4
python src/report.py
```

Scores are saved after each test set, so an interrupted evaluation resumes. Delete `results/*_scores.json` to start again.

## Run the demo

Use the `threshold` value from `results/scamsentry_2b_run2.json`.

```bash
# Linux and macOS
SCAMSENTRY_ADAPTER=PATH_OR_HUB_ID SCAMSENTRY_THRESHOLD=VALUE python app.py
```

```powershell
# Windows PowerShell
$env:SCAMSENTRY_ADAPTER="PATH_OR_HUB_ID"; $env:SCAMSENTRY_THRESHOLD="VALUE"; python app.py
```

## Train it yourself

The prepared training file is `data/scamsentry_train.jsonl`. To rebuild it from the original downloads:

```bash
python src/build_dataset.py --raw RAW_FOLDER --out data
python src/build_twins.py data/twins_test.txt data/test_twins.jsonl
python src/build_twins.py data/twins_test_extra.txt data/test_twins_extra.jsonl
python src/make_train_twins.py
python src/merge_training.py
python src/check_overlap.py
```

`RAW_FOLDER` holds the four public CSV files, named `a.csv` (scam-dialogue), `b.csv` (multi-agent), `c.csv` (single-agent)
and `yt.csv` (YouTube). Links are in the [dataset card](docs/DATASET_CARD.md).

Training uses Adaption credits. Set `ADAPTION_API_KEY`, then:

```bash
python src/launch_training.py start --spend   # starts one run and refuses to start a second
python src/launch_training.py fetch           # waits, then downloads the weights
python src/convert_adapter.py checkpoints/scamsentry checkpoints/scamsentry_text
python src/check_adapter.py checkpoints/scamsentry_text
```

These commands reproduce run 1. For the released run 2, add `--run 2` to both `launch_training.py` commands and use the
folders `checkpoints/scamsentry_run2` and `checkpoints/scamsentry_run2_text`.

The last two steps matter. AutoScientist names the layers for the image-and-text model, and loading them into the
text-only model leaves every trained layer at zero with only a warning. `check_adapter.py` fails if that happens.

## How it works

1. After each caller turn, the model receives the conversation so far.
2. Risk is the probability of the verdict `SCAM` against `SAFE`, read from one forward pass.
3. An alarm is raised when risk passes a threshold chosen on validation calls, where at most 5% of genuine calls may
   raise an alarm.
4. The model then completes its answer with the tactics it noticed and what to do next.

## Project layout

| Path | Contents |
|---|---|
| `src/build_dataset.py`, `make_train_twins.py`, `ingest_invented.py`, `merge_training.py` | Building and checking the data |
| `src/eval_llm.py`, `baseline_tfidf.py`, `metrics.py`, `report.py` | Evaluation |
| `src/adaption_pipeline.py`, `launch_training.py` | Adaptive Data and AutoScientist |
| `app.py` | Gradio demo |
| `notebooks/scamsentry_kaggle.ipynb` | Evaluation notebook for Kaggle |
| `tests/` | Tests for data handling and metrics (`pip install pytest`, then `python -m pytest tests`) |

## Limits

- It can miss scams and flag genuine callers. Don't use it as your only protection.
- Training calls are synthetic or written with AI help. The only real test calls are 20 YouTube transcripts, all scams.
- The two scam-twin tests have 22 and 24 calls, so one call changes a rate by 8 to 9 points.
- It works on English text. Turning live audio into text is not included.

## Licence

Apache-2.0. The base model and the public datasets are also listed as Apache-2.0 by their publishers.
