import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from build_dataset import parse, points, row
from ingest_invented import clean, transcript
from metrics import evaluate, pick_threshold

CALL = "Caller: Hello, this is Asha from the bank.\nReceiver: Yes?\nCaller: {}\nReceiver: Okay."
def rec(said, label): return dict(prompt=CALL.format(said), completion=label)

def test_task_wording_never_reaches_the_transcript():
    t = transcript("Classify this call.\n\n**Caller:** Hi there.\nReceiver: Who is it?\nCaller: The bank.\n\nIs it SCAM or SAFE?")
    assert t == [["Caller", "Hi there."], ["Receiver", "Who is it?"], ["Caller", "The bank."]]

def test_bad_rows_are_rejected():
    good = rec("Read me the code you received, please.", "SCAM")
    raw = [good, dict(good), rec("Visit any branch with your papers.", "SAFE"), rec("Something odd.", "MAYBE"),
           rec("This is a SCAM call.", "SCAM"), dict(prompt="Caller: Hi.", completion="SAFE"),
           rec("Both labels here today.", "SCAM"), rec("Both labels here today.", "SAFE")]
    kept, why = clean(raw, [])
    assert [c["label"] for c in kept] == [1, 0]
    assert why == {"duplicate": 1, "bad label": 1, "states the answer": 1, "too few caller turns": 1, "same call, both labels": 2}

def test_calls_like_held_out_ones_are_rejected():
    r = rec("Read me the code you received, please.", "SCAM")
    same = " ".join(t for _, t in transcript(r["prompt"]))
    kept, why = clean([r], [same, "completely different words about gardening"])
    assert not kept and why == {"resembles held-out call": 1}

def test_rows_only_show_the_conversation_so_far():
    c = dict(id="x", source="s", type="t", label=1, turns=parse("suspect: one innocent: two suspect: three"))
    assert points(c) == [1, 3]
    assert "two" not in row(c, 1)["prompt"] and "Suspect" not in row(c, 3)["prompt"]

def test_metrics_count_alarms_per_call():
    rows = [dict(call_id=c, turn=t, label=l, total_turns=3) for c, l in (("s", 1), ("g", 0)) for t in (1, 3)]
    m = evaluate(rows, [.1, .9, .2, .3], .5)
    assert m["ever_alarmed_recall"] == 1 and m["false_alarm_rate"] == 0 and m["mean_caller_turns_to_alarm"] == 2
    assert .3 < pick_threshold(rows, [.1, .9, .2, .3]) < .31
