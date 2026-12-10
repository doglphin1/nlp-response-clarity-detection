"""Run QEvasion majority and TF-IDF baselines on the supplied official splits."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import pyarrow
from pyarrow.parquet import read_table
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

FIELDS = ("question", "interview_answer", "clarity_label", "url")
LABELS = ("Clear Reply", "Ambivalent", "Clear Non-Reply")
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    inputs = {}
    dataset = {}
    for split in ("train", "test"):
        path = args.data_dir / f"{split}-00000-of-00001.parquet"
        inputs[split] = {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
        dataset[split] = read_table(path, columns=list(FIELDS)).to_pylist()
    train, test = dataset["train"], dataset["test"]
    for split, rows in dataset.items():
        if not rows or any(not row["question"] or not row["interview_answer"] or
                           row["clarity_label"] not in LABELS for row in rows):
            raise ValueError(f"Missing text or unsupported clarity label in {split}")
    y_train = [row["clarity_label"] for row in train]
    y_test = [row["clarity_label"] for row in test]
    majority = Counter(y_train).most_common(1)[0][0]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])

    def texts(rows):
        return [f"{row['question']} qaseparator {row['interview_answer']}" for row in rows]

    start = perf_counter()
    model.fit(texts(train), y_train)
    fit_seconds = perf_counter() - start
    pred_a = model.predict(texts(test))
    prob_a = model.predict_proba(texts(test))
    pred_majority = [majority] * len(test)
    vocab_size = len(model.named_steps["tfidf"].vocabulary_)
    model.set_params(tfidf__ngram_range=(1, 1))
    model.fit(texts(train), y_train)
    pred_unigram = model.predict(texts(test))
    scores = {}
    for name, values in (("majority", pred_majority), ("baseline_a", pred_a), ("baseline_a_unigram", pred_unigram)):
        scores[name] = {
            "accuracy": float(accuracy_score(y_test, values)),
            "macro_f1": float(f1_score(y_test, values, labels=LABELS, average="macro", zero_division=0)),
            "per_class": {key: value for key, value in classification_report(
                y_test, values, labels=LABELS, output_dict=True, zero_division=0
            ).items() if key in LABELS},
            "confusion_matrix": confusion_matrix(y_test, values, labels=LABELS).tolist(),
        }
    report = {
        "labels": LABELS, "inputs": inputs, "split": "official", "random_seed": SEED,
        "versions": {"scikit_learn": sklearn.__version__, "pyarrow": pyarrow.__version__},
        "configuration": {"majority_label": majority, "ngram_range": [1, 2], "min_df": 2,
                          "sublinear_tf": True, "lr_max_iter": 1000, "lr_C": 1.0,
                          "fit_seconds": fit_seconds, "vocab_size": vocab_size},
        "lengths_whitespace_tokens": {
            split: {field: mean(len(re.findall(r"\S+", row[field])) for row in rows)
                    for field in ("question", "interview_answer")}
            for split, rows in dataset.items()
        },
        "scores": scores,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "qevasion_baseline_a.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "qevasion_baseline_a_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "gold", "majority_prediction", "baseline_a_prediction",
                         *[f"majority_p_{label}" for label in LABELS],
                         *[f"baseline_a_p_{label}" for label in model.classes_]])
        for i, (gold, prediction, probabilities) in enumerate(zip(y_test, pred_a, prob_a)):
            writer.writerow([i, gold, majority, prediction, *[float(label == majority) for label in LABELS],
                             *probabilities])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


