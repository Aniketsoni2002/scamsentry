"""Build the Kaggle model and notebook folders from the Hugging Face release; upload only with --publish.

Needs a Kaggle API token in ~/.kaggle. Run src/publish_hf.py first, because this reuses its checked release folder.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE, OUT, SLUG = ROOT/"checkpoints"/"hf_release", ROOT/"checkpoints"/"kaggle_release", "scamsentry-qwen3-5-2b"

def build(owner, private):
    if not (RELEASE/"adapter_model.safetensors").exists():
        sys.exit("No release folder. Run src/publish_hf.py first.")
    card = (RELEASE/"README.md").read_text(encoding="utf-8").split("---\n", 2)[2]  # drop the Hugging Face header
    shutil.rmtree(OUT, ignore_errors=True)
    model, weights, notebook = OUT/"model", OUT/"weights", OUT/"notebook"
    model.mkdir(parents=True); notebook.mkdir(); shutil.copytree(RELEASE, weights)
    write = lambda folder, name, data: (folder/name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    write(model, "model-metadata.json", dict(ownerSlug=owner, title="ScamSentry Qwen3.5-2B", slug=SLUG, isPrivate=private,
          subtitle="Turn-by-turn phone scam detection (LoRA)", description=card, publishTime="", provenanceSources="https://github.com/Aniketsoni2002/scamsentry"))
    write(weights, "model-instance-metadata.json", dict(ownerSlug=owner, modelSlug=SLUG, instanceSlug="lora", framework="transformers",
          overview="LoRA adapter for Qwen/Qwen3.5-2B", usage="See src/eval_llm.py at https://github.com/Aniketsoni2002/scamsentry", licenseName="Apache 2.0",
          fineTunable=True, trainingData=[], modelInstanceType="ExternalVariant", baseModelInstanceId=0, externalBaseModelUrl="https://huggingface.co/Qwen/Qwen3.5-2B"))
    shutil.copy(ROOT/"notebooks"/"scamsentry_kaggle.ipynb", notebook)
    write(notebook, "kernel-metadata.json", dict(id=f"{owner}/scamsentry-evaluation", title="ScamSentry evaluation", code_file="scamsentry_kaggle.ipynb",
          language="python", kernel_type="notebook", is_private=str(private).lower(), enable_gpu="true", enable_tpu="false", enable_internet="true", machine_shape="NvidiaTeslaT4",
          dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[]))
    return model, weights, notebook

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--owner", required=True, help="your Kaggle username")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--start", choices=["model", "weights", "notebook"], default="model", help="resume from this step")
    ap.add_argument("--skip-notebook", action="store_true", help="upload the model only")
    ap.add_argument("--private", action="store_true", help="upload so that only you can see it"); a = ap.parse_args()
    model, weights, notebook = build(a.owner, a.private)
    for f in sorted(p for p in OUT.rglob("*") if p.is_file()):
        print(f.relative_to(OUT), f.stat().st_size)
    if a.publish:
        cli = [sys.executable, "-c", "from kaggle.cli import main; main()"]
        steps = (["models", "create", "-p", str(model)], ["models", "instances", "create", "-p", str(weights)], ["kernels", "push", "-p", str(notebook)])
        for args in steps[["model", "weights", "notebook"].index(a.start):3 - a.skip_notebook]:
            done = subprocess.run(cli + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
            said = (done.stdout + done.stderr).strip(); print(said[-600:])
            if done.returncode or "error" in said.lower():  # the CLI can print an error and still exit with 0
                sys.exit("Kaggle refused: " + " ".join(args[:3]))
