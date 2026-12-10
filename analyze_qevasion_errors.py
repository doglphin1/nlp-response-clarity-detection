"""Analyze paired predictions from the official QEvasion test split."""
import csv
import json
from pathlib import Path
from hashlib import sha256
from statistics import median

from pyarrow.parquet import read_table
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from run_baseline_a import LABELS, SEED
from audit_qevasion import normalize

out = Path("results")
a_report = json.loads((out / "qevasion_baseline_a.json").read_text(encoding="utf-8"))
b_report = json.loads((out / "qevasion_baseline_b.json").read_text(encoding="utf-8"))
if a_report["inputs"] != b_report["inputs"]:
    raise ValueError("A and B used different datasets")

def load_split(split):
    meta = a_report["inputs"][split]
    path = Path(meta["file"])
    if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Unexpected {split} file")
    return read_table(path, columns=["question", "interview_answer", "clarity_label", "url"]).to_pylist()

def load_predictions(name):
    with (out / f"qevasion_baseline_{name}_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["test_row"]): row for row in csv.DictReader(stream)}

train, test = load_split("train"), load_split("test")
a, b = load_predictions("a"), load_predictions("b")
if set(a) != set(b) or set(a) != set(range(len(test))):
    raise ValueError("Prediction files do not cover the same test rows")
for i, row in enumerate(test):
    if a[i]["gold"] != b[i]["gold"] or a[i]["gold"] != row["clarity_label"]:
        raise ValueError(f"Gold label differs at test row {i}")

def summarize(indices):
    gold = [test[i]["clarity_label"] for i in indices]
    def score(predictions):
        return {"accuracy": accuracy_score(gold, predictions),
                "macro_f1": f1_score(gold, predictions, labels=LABELS, average="macro", zero_division=0)}
    return {"rows": len(indices), "class_counts": {label: gold.count(label) for label in LABELS},
            "A": score([a[i]["baseline_a_prediction"] for i in indices]),
            "B": score([b[i]["baseline_b_prediction"] for i in indices])}

lengths = [len(row["interview_answer"].split()) for row in test]
threshold = median(lengths)
train_urls = {normalize(row["url"]).rstrip("/") for row in train}
seen = [normalize(row["url"]).rstrip("/") in train_urls for row in test]
groups = {
    "shorter_answers": summarize([i for i,n in enumerate(lengths) if n <= threshold]),
    "longer_answers": summarize([i for i,n in enumerate(lengths) if n > threshold]),
    "seen_interview_urls": summarize([i for i,value in enumerate(seen) if value]),
    "unseen_interview_urls": summarize([i for i,value in enumerate(seen) if not value]),
}
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)),
    ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
])
pipeline.fit([f"{r['question']} qaseparator {r['interview_answer']}" for r in train],
             [r["clarity_label"] for r in train])
predict_check = pipeline.predict([f"{r['question']} qaseparator {r['interview_answer']}" for r in test])
if any(pred != a[i]["baseline_a_prediction"] for i,pred in enumerate(predict_check)):
    raise ValueError("Refitted baseline A differs from stored predictions")
features = pipeline.named_steps["tfidf"].get_feature_names_out()
lr = pipeline.named_steps["lr"]
top = {label: [{"token": features[i], "coefficient": float(row[i])}
               for i in row.argsort()[-8:][::-1]]
       for label,row in zip(lr.classes_,lr.coef_)}
ids = [184,258,212,307,72]
cases = [{"test_row":i,"gold":a[i]["gold"],"A":a[i]["baseline_a_prediction"],
          "B":b[i]["baseline_b_prediction"],"answer_words":lengths[i],"seen_url":seen[i]} for i in ids]
data = {"baseline_A":"TF-IDF unigram+bigram (predictions available per row)",
        "length_threshold_words":threshold,"groups":groups,"baseline_a_top_positive_features":top,
        "qualitative_cases":cases}
(output := out / "qevasion_error_analysis.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(output)
for key,group in groups.items():
    print(key,group)
print("Length threshold:",threshold)
for label,features in top.items():
    print(label, [item["token"] for item in features])

