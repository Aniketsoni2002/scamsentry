"""Call-level and early-warning metrics, shared by every model so comparisons are fair."""
import collections
from sklearn.metrics import f1_score, roc_auc_score

def evaluate(rows, scores, threshold):
    calls = collections.defaultdict(list)
    for r, s in zip(rows, scores):
        calls[r["call_id"]].append((r["turn"], float(s), r["label"], r["total_turns"]))
    calls = [sorted(v) for v in calls.values()]
    y = [c[0][2] for c in calls]; out = dict(calls=len(calls), scam_calls=sum(y), threshold=threshold)
    both = len(set(y)) == 2
    for frac in (.25, .5, .75, 1.0):
        # latest score available by this point of the call (the first caller turn at minimum)
        s = [([t[1] for t in c if t[0] <= frac * c[0][3]] or [c[0][1]])[-1] for c in calls]
        p = [v >= threshold for v in s]; k = f"at_{int(frac*100)}pct"
        out[k] = dict(recall=sum(a and b for a, b in zip(p, y)) / max(1, sum(y)))
        if both:
            out[k].update(f1=f1_score(y, p), auc=roc_auc_score(y, s))
    first = [next((i + 1 for i, t in enumerate(c) if t[1] >= threshold), None) for c in calls]
    hit = [f for f, l in zip(first, y) if l and f]
    out["ever_alarmed_recall"] = len(hit) / max(1, sum(y))
    out["mean_caller_turns_to_alarm"] = sum(hit) / len(hit) if hit else None
    if both:
        out["false_alarm_rate"] = sum(bool(f) for f, l in zip(first, y) if not l) / y.count(0)
    return out

def pick_threshold(rows, scores, max_false_alarm=0.05):
    """Lowest validation threshold whose per-call false-alarm rate stays within budget."""
    peak = {}
    for r, s in zip(rows, scores):
        if not r["label"]:
            peak[r["call_id"]] = max(peak.get(r["call_id"], 0), float(s))
    v = sorted(peak.values(), reverse=True)
    return v[int(max_false_alarm * len(v))] + 1e-6
