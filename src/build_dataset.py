"""Turn whole-call transcripts into turn-by-turn scam-warning examples.

Leakage controls:
  * speaker names are normalised to Caller/Receiver ("Suspect"/"Innocent" give the label away)
  * near-duplicate calls (TF-IDF cosine > 0.6) always land in the same split
  * source C is never trained on; calls in it that resemble training calls are dropped
  * training uses call prefixes, so total call length is not a usable shortcut
"""
import argparse, collections, csv, json, random, re
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

ROLE = re.compile(r"\b(caller|receiver|suspect|innocent)\s*:", re.I)
CALLER = {"caller", "suspect"}
LONG_NUMBER = re.compile(r"(?:\d[\s().-]?){7,}")  # phone, card or account numbers in real calls
SIM = 0.6
INSTRUCTION = ("You are monitoring a live phone call. Using only the conversation so far, decide whether "
               "the caller is running a scam. Reply with JSON containing verdict (SCAM or SAFE), "
               "tactics (a list) and advice.")
# Weak labels: patterns applied to caller turns only. Documented as heuristic, not human annotation.
TACTICS = {
    "asks_sensitive_info": r"(confirm|verify|provide|give|need|have|tell)\b[^.?!]{0,60}\b(social security|ssn|password|pin\b|otp|card number|account number|bank account|routing|date of birth|cvv)",
    "asks_payment": r"gift card|wire transfer|processing fee|bitcoin|crypto|western union|(pay|send)\b[^.?!]{0,30}\b(fee|fine|tax|\$)",
    "remote_access": r"teamviewer|anydesk|remote(ly)? (access|connect)|download (a|the|this|our)\b[^.?!]{0,30}(software|tool|program|app)",
    "urgency_or_threat": r"immediate(ly)?|right away|urgent|act (now|fast|quickly)|arrest|warrant|legal action|suspend|expire|limited time",
    "claims_authority": r"\bofficer\b|social security administration|\birs\b|microsoft|federal|badge number|investigator",
    "too_good_offer": r"congratulations|you('ve| have) (won|been selected)|free (gift|vacation|trip)|\bprize\b|owed a refund|eligible for a refund",
}
TACTICS = {k: re.compile(v, re.I) for k, v in TACTICS.items()}

def advice(label, tactics):
    if not label:
        return "No scam signs so far. Never share passwords, PINs or one-time codes."
    if "remote_access" in tactics:
        return "Do not install anything or allow remote access. Hang up and contact the company yourself."
    if "asks_payment" in tactics:
        return "Do not pay. Hang up and call the organisation on its official number."
    if "asks_sensitive_info" in tactics:
        return "Do not share personal or bank details. Hang up and call the official number."
    return "Be careful and share nothing. Hang up and verify using an official number."

def parse(text):
    parts, turns = ROLE.split(text), []
    for role, said in zip(parts[1::2], parts[2::2]):
        said = " ".join(said.split())
        if not said:
            continue
        who = "Caller" if role.lower() in CALLER else "Receiver"
        if turns and turns[-1][0] == who:
            turns[-1][1] += " " + said
        else:
            turns.append([who, said])
    return turns

def load(path, source):
    calls = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            text = r["dialogue"]
            if source == "youtube":  # real people: keep the shape of the number, hide its digits
                text = LONG_NUMBER.sub(lambda m: re.sub(r"\d", "0", m.group()), text)
            turns = parse(text)
            if sum(w == "Caller" for w, _ in turns) >= 2:
                calls.append(dict(id=f"{source}-{i}", source=source, type=r["type"],
                                  label=int(r.get("label") or r.get("labels")), turns=turns))
    return calls

def row(call, n):
    seen = call["turns"][:n]
    said = " ".join(t for w, t in seen if w == "Caller")
    tactics = [k for k, p in TACTICS.items() if p.search(said)] if call["label"] else []
    return dict(call_id=call["id"], source=call["source"], type=call["type"], label=call["label"],
                turn=n, total_turns=len(call["turns"]),
                prompt=INSTRUCTION + "\n\nConversation so far:\n" + "\n".join(f"{w}: {t}" for w, t in seen),
                completion=json.dumps(dict(verdict="SCAM" if call["label"] else "SAFE", tactics=tactics,
                                           advice=advice(call["label"], tactics))))

def points(call):
    return [i + 1 for i, (w, _) in enumerate(call["turns"]) if w == "Caller"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); rng = random.Random(a.seed); raw, out = Path(a.raw), Path(a.out)
    calls = load(raw/"a.csv", "dialogue") + load(raw/"b.csv", "multi_agent") + load(raw/"c.csv", "single_agent")
    text = [" ".join(t for _, t in c["turns"]) for c in calls]
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(text)
    S = (X @ X.T).tocsr(); S.data[S.data <= SIM] = 0; S.eliminate_zeros()
    _, group = connected_components(S, directed=False)
    pool = [i for i, c in enumerate(calls) if c["source"] != "single_agent"]
    groups = sorted({group[i] for i in pool}); rng.shuffle(groups)
    k = len(groups) // 10; test_g, val_g = set(groups[:k]), set(groups[k:2*k])
    split = collections.defaultdict(list)
    for i in pool:
        split["test_seen_sources" if group[i] in test_g else "val" if group[i] in val_g else "train"].append(calls[i])
    used = {group[i] for i in pool}
    held = [i for i, c in enumerate(calls) if c["source"] == "single_agent"]
    split["test_unseen_source"] = [calls[i] for i in held if group[i] not in used]
    split["test_real_youtube"] = load(raw/"yt.csv", "youtube")
    stats = dict(seed=a.seed, near_duplicate_cosine=SIM,
                 dropped_from_unseen=len(held) - len(split["test_unseen_source"]), splits={})
    for name, cs in split.items():
        rows = []
        for c in cs:
            p = points(c)
            if name == "train":  # one early, one middle, one late view of each call
                t = max(1, len(p) // 3)
                p = sorted({rng.choice(s) for s in (p[:t], p[t:2*t], p[2*t:]) if s})
            rows += [row(c, n) for n in p]
        if name == "train":
            rng.shuffle(rows)
        with open(out/f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        stats["splits"][name] = dict(calls=len(cs), scam_calls=sum(c["label"] for c in cs), rows=len(rows))
    (out/"stats.json").write_text(json.dumps(stats, indent=2)); print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
