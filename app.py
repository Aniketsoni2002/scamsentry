"""ScamSentry demo: replay a call turn by turn and watch the model's risk score change.

Every score and explanation comes from the loaded model; nothing is scripted.
  SCAMSENTRY_MODEL      base model id (default Qwen/Qwen3.5-2B)
  SCAMSENTRY_ADAPTER    path or Hub id of the trained LoRA adapter
  SCAMSENTRY_THRESHOLD  alarm threshold chosen on validation data (see results/)
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from build_dataset import INSTRUCTION, parse  # noqa: E402
from build_twins import read  # noqa: E402
from eval_llm import load_model, render, score  # noqa: E402

MODEL = os.environ.get("SCAMSENTRY_MODEL", "Qwen/Qwen3.5-2B")
ADAPTER = os.environ.get("SCAMSENTRY_ADAPTER")
THRESHOLD = float(os.environ.get("SCAMSENTRY_THRESHOLD", "0.5"))
tok, model = load_model(MODEL, ADAPTER)

CALLS = read(Path(__file__).parent / "data" / "twins_test.txt")
SAMPLES = {f"{c['type'].replace('_', ' ').title()} - {'scam' if c['label'] else 'genuine'}":
           "\n".join(f"{who}: {said}" for who, said in c["turns"]) for c in CALLS}


def build_prompt(turns):
    return INSTRUCTION + "\n\nConversation so far:\n" + "\n".join(f"{w}: {t}" for w, t in turns)


@torch.inference_mode()
def explain(prompt, verdict):
    """Let the model finish its own JSON after the verdict decided by the threshold."""
    # Include the comma: the tokenizer joins it to the quote, so stopping before it makes the model skip it.
    start = render(tok, prompt) + verdict + '",'
    x = tok(start, return_tensors="pt", add_special_tokens=False).to(model.device)
    y = model.generate(**x, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
    text = tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True)
    try:
        answer, _ = json.JSONDecoder().raw_decode('{"verdict": "' + verdict + '",' + text)
        tactics = ", ".join(str(t).replace("_", " ") for t in answer.get("tactics", [])) or "none named"
        return f"**Tactics:** {tactics}\n\n**Advice:** {answer.get('advice', 'none given')}"
    except (json.JSONDecodeError, AttributeError, TypeError):
        return f"The model did not return valid JSON. Raw output:\n\n```\n{text}\n```"


def replay(transcript):
    turns = parse(transcript)
    if not any(w == "Caller" for w, _ in turns):
        raise gr.Error("Start each line with 'Caller:' or 'Receiver:'.")
    chat, table, alarm = [], [], None
    for i, (who, said) in enumerate(turns, 1):
        chat.append({"role": "user" if who == "Receiver" else "assistant", "content": f"**{who}:** {said}"})
        if who != "Caller":
            yield chat, gr.skip(), gr.skip(), gr.skip(), table
            continue
        prompt = build_prompt(turns[:i])
        risk = score(tok, model, [{"prompt": prompt}], 1)[0]
        if alarm is None and risk >= THRESHOLD:
            alarm = i
        table.append([i, round(100 * risk, 1), "ALARM" if risk >= THRESHOLD else "ok"])
        status = f"## Warning raised at turn {alarm}" if alarm else "## No warning so far"
        if alarm and risk < THRESHOLD:
            status += "\nThe risk has since dropped below the alarm level."
        details = explain(prompt, "SCAM" if risk >= THRESHOLD else "SAFE")
        yield chat, round(100 * risk, 1), status, details, table


with gr.Blocks(title="ScamSentry") as demo:
    gr.Markdown("# ScamSentry\nWarns about a scam **during** the call, not after it.")
    if not ADAPTER:
        gr.Markdown("**Note: no trained adapter is loaded. These scores come from the untouched base model.**")
    with gr.Row():
        with gr.Column():
            pick = gr.Dropdown(list(SAMPLES), label="Sample call (from the held-out test set)")
            box = gr.Textbox(label="Transcript", lines=12, placeholder="Caller: ...\nReceiver: ...")
            go = gr.Button("Play call", variant="primary")
        with gr.Column():
            status = gr.Markdown("## Ready")
            meter = gr.Slider(0, 100, value=0, label="Scam risk (%)", interactive=False)
            details = gr.Markdown()
            chat = gr.Chatbot(label="Live call", height=320)
    history = gr.Dataframe(headers=["Turn", "Risk %", "Status"], label="Risk after each caller turn")
    with gr.Accordion("How it works", open=False):
        gr.Markdown(
            f"After each caller turn the model reads the conversation so far. Risk is the probability it gives "
            f"the verdict SCAM against SAFE. The alarm threshold is {THRESHOLD:.2f}.\n\n"
            "**Limits:** it was trained on synthetic calls and it can miss scams or flag genuine callers. "
            "Tactic labels were learned from keyword rules. Don't use it as your only protection.")
    pick.change(SAMPLES.get, pick, box)
    go.click(replay, box, [chat, meter, status, details, history])

if __name__ == "__main__":
    demo.launch()
