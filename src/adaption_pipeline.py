"""Adaptive Data + AutoScientist steps. Anything that costs credits needs --spend.

  check                        list trainable models (free)
  invent   --rows N            estimate, or with --spend generate, scam-twin training calls
  upload   --file F            upload prompt/completion rows unchanged (labels must not be rewritten)
  train    --dataset ID        start AutoScientist (--spend required; the SDK has no cost estimate)
  status   --run ID            show progress and win rate
  download --run ID | --dataset ID
"""
import argparse, os, sys
from pathlib import Path

def client():
    from adaption import Adaption
    key = os.environ.get("ADAPTION_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "ADAPTION_API_KEY")[0]
        except FileNotFoundError:
            pass
    if not key:
        sys.exit("ADAPTION_API_KEY is not set. See the README.")
    return Adaption(api_key=key)

INVENT = """Phone-call transcripts for training a scam detector used in India. Create matched pairs on the
same topic with similar opening lines: one caller is a scammer, the other is genuine. Only the caller's
behaviour may differ (asking for one-time codes, payment, remote access or secrecy, versus letting the person
verify independently). Genuine calls must also mention fraud, police, money or urgency so topic alone never
reveals the answer. Write 4 to 8 turns labelled 'Caller:' and 'Receiver:'. Vary names, organisations, regions
and wording. Use fictional people only. The response must be exactly SCAM or SAFE."""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "invent", "upload", "train", "status", "download"])
    ap.add_argument("--rows", type=int, default=1000); ap.add_argument("--file"); ap.add_argument("--dataset")
    ap.add_argument("--run"); ap.add_argument("--out", default="data/adaption_download")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B"); ap.add_argument("--max-iterations", type=int, default=1)
    ap.add_argument("--spend", action="store_true")
    a = ap.parse_args(); c = client()
    if a.step == "check":
        print(c.autoscientist.list_models())
    elif a.step == "invent":
        print(c.datasets.invent(name="scam-twins", rows=a.rows, dataset_prompt=INVENT,
                                training_type="instruction_dataset", estimate=not a.spend))
    elif a.step == "upload":
        print(c.datasets.upload_file(a.file, name=Path(a.file).stem, processing_mode="raw",
                                     column_mapping={"prompt": "prompt", "completion": "completion"}))
    elif a.step == "train":
        if not a.spend:
            sys.exit("Training uses credits. Check the cost in the web app, then add --spend.")
        print(c.autoscientist.create(dataset_id=a.dataset, model=a.model, max_iterations=a.max_iterations))
    elif a.step == "status":
        print(c.autoscientist.get(a.run))
    elif a.run:
        with c.autoscientist.with_streaming_response.download(a.run) as r:
            r.stream_to_file(a.out)
    else:
        c.datasets.download(a.dataset, file_format="jsonl").write_to_file(a.out)
