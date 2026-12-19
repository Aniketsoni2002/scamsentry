"""Simple baselines: TF-IDF + logistic regression, trained without and with the scam twins."""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from metrics import evaluate, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("test_twins", "test_twins_extra", "test_real_youtube", "test_unseen_source", "test_seen_sources")
load = lambda n: [json.loads(l) for l in open(ROOT/"data"/f"{n}.jsonl", encoding="utf-8")]
text = lambda rows: [r["prompt"].split("Conversation so far:\n", 1)[1] for r in rows]
val = load("val") + load("val_twins")  # same threshold data for every model
for name, parts in (("tfidf_public_only", ["train"]), ("tfidf_with_twins", ["train", "train_twins"])):
    train = [r for r in load("train_final") if r["part"] in parts]
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegression(C=10, max_iter=2000))
    m.fit(text(train), [r["label"] for r in train])
    p = lambda rows: m.predict_proba(text(rows))[:, 1]
    th = pick_threshold(val, p(val))
    res = dict(model=name, tests={n: evaluate(load(n), p(load(n)), th) for n in TESTS})
    (ROOT/"results"/f"{name}.json").write_text(json.dumps(res, indent=2))
    for n, r in res["tests"].items():
        print(name, n, {k: round(r[k], 3) for k in ("ever_alarmed_recall", "false_alarm_rate") if k in r}, "final AUC", round(r["at_100pct"].get("auc", float("nan")), 3))
