"""Inspect the local GLUE/QNLI Parquet splits before transfer experiments."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

from pyarrow.parquet import read_table

from audit_qevasion import normalize

DATASET = "nyu-mll/glue:qnli"
LABELS = {0: "entailment", 1: "not_entailment", -1: "unreleased"}
FIELDS = ("idx", "question", "sentence", "label")


def summarize(path):
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    rows = read_table(path, columns=list(FIELDS)).to_pylist()
    labels = Counter(row["label"] for row in rows)
    if set(labels) - set(LABELS):
        raise ValueError(f"Unexpected label values in {path}: {list(labels)}")
    pairs = Counter((normalize(row["question"]), normalize(row["sentence"])) for row in rows)
    questions = {q for q, _ in pairs if q}
    info = {
        "file": path.name,
        "sha256": checksum,
        "rows": len(rows),
        "labels": {LABELS[label]: count for label, count in sorted(labels.items())},
        "blank_question": sum(not normalize(row["question"]) for row in rows),
        "blank_sentence": sum(not normalize(row["sentence"]) for row in rows),
        "duplicate_pair_extra_rows": sum(count - 1 for count in pairs.values()),
        "unique_question_keys": len(questions),
        "average_question_words": mean(len((row["question"] or "").split()) for row in rows),
        "average_sentence_words": mean(len((row["sentence"] or "").split()) for row in rows),
    }
    return info, pairs, questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/qnli"))
    parser.add_argument("--output", type=Path, default=Path("results/qnli_audit.json"))
    args = parser.parse_args()
    details = {}
    keys = {}
    for split in ("train", "validation", "test"):
        details[split], *keys[split] = summarize(args.data_dir / f"{split}-00000-of-00001.parquet")
    train_pairs, train_questions = keys["train"]
    eval_pairs, eval_questions = keys["validation"]
    overlap = train_pairs.keys() & eval_pairs.keys()
    report = {
        "dataset": DATASET,
        "fields": {"text_a": "question", "text_b": "sentence", "label": "label"},
        "splits": details,
        "planned_evaluation_split": "validation",
        "train_validation_overlap": {
            "normalized_pair_keys": len(overlap),
            "validation_rows_on_shared_pair_keys": sum(eval_pairs[key] for key in overlap),
            "normalized_question_keys": len(train_questions & eval_questions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported = json.dumps(report, indent=2, ensure_ascii=False)
    args.output.write_text(exported + "\n", encoding="utf-8")
    print(exported)


if __name__ == "__main__":
    main()

