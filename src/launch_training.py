"""Upload the merged training file and start exactly one AutoScientist run, then fetch its checkpoint.

  python src/launch_training.py start --spend   upload, check the row count, start one run
  python src/launch_training.py fetch           wait for that run, then download and unpack the weights
The run id is saved, and `start` refuses to run again while it exists, so credits cannot be spent twice.
"""
import argparse, hashlib, json, sys, tarfile
from pathlib import Path
from adaption_pipeline import client

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT/"data"/"scamsentry_train.jsonl", ROOT/"checkpoints"
RUN, FOLDER = ROOT/"results"/"autoscientist_run.json", "scamsentry"  # run 1; main() switches these for run 2
# Run 1 used AutoScientist's recommended settings (learning rate 1e-5, one pass) and took only 27 steps.
# Run 2 uses a 10x higher learning rate and three passes. Batch size 8 is the only value allowed for this model.
RUN2_SETTINGS = dict(training_type="lora", n_epochs=3, learning_rate=1e-4, batch_size=8, lora_r=16, lora_alpha=32)
MODEL = "Qwen/Qwen3.5-2B"

def start(spend):
    if RUN.exists():
        sys.exit(f"A run was already started: {RUN.read_text()}")
    if not spend:
        sys.exit("This spends credits. Add --spend to confirm.")
    raw = DATA.read_bytes(); n = raw.count(b"\n"); digest = hashlib.sha256(raw).hexdigest()
    c = client()
    assert MODEL in {m.id for m in c.autoscientist.list_models().models}, f"{MODEL} is no longer offered"
    d = c.datasets.upload_file(str(DATA), name="scamsentry_train_final", processing_mode="raw",
                               column_mapping={"prompt": "prompt", "completion": "completion"})
    s = c.datasets.wait_for_completion(d.dataset_id, timeout=480)
    if s.status != "succeeded" or s.row_count != n:
        sys.exit(f"Upload problem, training not started: status {s.status}, rows {s.row_count} of {n}, {s.error_data}")
    run = c.autoscientist.create(dataset_id=d.dataset_id, model=MODEL, training_method="instruction",
                                 max_iterations=1, idempotency_key=f"scamsentry-{digest[:24]}")
    RUN.write_text(json.dumps(dict(run_id=run.id, dataset_id=d.dataset_id, model=MODEL, rows=n, data_sha256=digest), indent=2))
    print("started", run)

def start_run2(spend):
    """Second and last run: same uploaded data and model, stronger settings."""
    if RUN.exists():
        sys.exit(f"Run 2 was already started: {RUN.read_text()}")
    if not spend:
        sys.exit("This spends credits. Add --spend to confirm.")
    first = json.loads((ROOT/"results"/"autoscientist_run.json").read_text())
    run = client().autoscientist.create(dataset_id=first["dataset_id"], model=MODEL, training_method="instruction", max_iterations=1,
                                        hyperparams=RUN2_SETTINGS, idempotency_key=f"scamsentry-run2-b8-{first['data_sha256'][:20]}")
    RUN.write_text(json.dumps(dict(run_id=run.id, dataset_id=first["dataset_id"], model=MODEL, rows=first["rows"],
                                   data_sha256=first["data_sha256"], settings=RUN2_SETTINGS), indent=2))
    print("started", run)

def unpack(archive, folder):
    """The docs call it .tgz, but the download is Zstandard-compressed. Accept both; filter="data" blocks unsafe paths."""
    with open(archive, "rb") as f:
        zstd = f.read(4) == b"\x28\xb5\x2f\xfd"; f.seek(0)
        if zstd:
            import zstandard
            with zstandard.ZstdDecompressor().stream_reader(f) as z, tarfile.open(fileobj=z, mode="r|") as t:
                t.extractall(folder, filter="data")
        else:
            with tarfile.open(fileobj=f) as t:
                t.extractall(folder, filter="data")

def fetch():
    c = client(); info = json.loads(RUN.read_text())
    run = c.autoscientist.wait_for_completion(info["run_id"], timeout=4 * 3600)
    print(run)
    info.update(status=run.status, best_win_rate=getattr(run, "best_win_rate", None)); RUN.write_text(json.dumps(info, indent=2))
    if run.status != "succeeded" or not run.download_available:
        sys.exit("No checkpoint to download")
    OUT.mkdir(exist_ok=True); tgz = OUT/f"{FOLDER}.tar.zst"
    with c.autoscientist.with_streaming_response.download(info["run_id"]) as r:
        r.stream_to_file(tgz)
    unpack(tgz, OUT/FOLDER)
    for f in sorted((OUT/FOLDER).rglob("*")):
        print(f.relative_to(OUT), f.stat().st_size)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["start", "fetch"]); ap.add_argument("--spend", action="store_true")
    ap.add_argument("--run", type=int, choices=[1, 2], default=1)
    a = ap.parse_args()
    if a.run == 2:
        RUN, FOLDER = ROOT/"results"/"autoscientist_run2.json", "scamsentry_run2"
    if a.step == "fetch":
        fetch()
    else:
        (start if a.run == 1 else start_run2)(a.spend)
