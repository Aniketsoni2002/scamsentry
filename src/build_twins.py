"""Convert the hand-written scam-twin calls (same topic, different caller behaviour) to JSONL."""
import json, sys
from build_dataset import row, points

def read(path):
    calls = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("#"):
            kind, label = line[1:].strip().split("|")
            calls.append(dict(id=f"twin-{kind}-{label}", source="scam_twins", type=kind, label=int(label), turns=[]))
        elif line:
            calls[-1]["turns"].append(("Caller" if line[0] == "C" else "Receiver", line[2:].strip()))
    return calls

if __name__ == "__main__":
    calls = read(sys.argv[1])
    rows = [row(c, n) for c in calls for n in points(c)]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(len(calls), "calls", sum(c["label"] for c in calls), "scam", len(rows), "rows")
