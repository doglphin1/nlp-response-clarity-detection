"""Evaluate direct and target-trained A/B models on labeled QNLI validation data."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from pyarrow.parquet import read_table
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from tokenizers import Tokenizer

from run_baseline_a import SEED
from run_baseline_b import MODEL_ID, MAX_LENGTH, encode

TARGET_LABELS = (0, 1)
LABEL_NAMES = ("entailment", "not_entailment")
MAPPING = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 1}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verified_rows(folder, metadata, columns):
    path = folder / metadata["file"]
    if checksum(path) != metadata["sha256"]:
        raise ValueError(f"Input differs from audited data: {path}")
    return read_table(path, columns=columns).to_pylist()


def texts(rows):
    return [f"{first} qaseparator {second}" for first, second in rows]


def fit_a(rows, labels):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    return pipeline.fit(texts(rows), labels)


def fit_b(features, labels):
    return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(features, labels)


def features_for(pairs, name, tokenizer, session, cache_dir, fingerprint):
    path = cache_dir / f"{name}_{fingerprint[:20]}.npy"
    shape = (len(pairs), 768)
    if path.exists():
        features = np.load(path, allow_pickle=False)
        if features.shape != shape or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature cache: {path}")
        print(f"Reused {name} MiniLM features: {features.shape}", flush=True)
        return features

    first = encode([a for a, _ in pairs], tokenizer, session, f"{name} question")
    second = encode([b for _, b in pairs], tokenizer, session, f"{name} text")
    features = np.concatenate((first, second), axis=1)
    if features.shape != shape or not np.isfinite(features).all():
        raise ValueError(f"Invalid features: {name}")
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.save(stream, features, allow_pickle=False)
    pending.replace(path)
    return features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=Path("."))
    p.add_argument("--target-dir", type=Path, default=Path("data/qnli"))
    p.add_argument("--model-dir", type=Path, default=Path("models/minilm"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--cache-dir", type=Path, default=Path("work/transfer_cache"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    out = args.output_dir
    source_meta = json.loads((out / "qevasion_baseline_b.json").read_text(encoding="utf-8"))
    target_meta = json.loads((out / "qnli_audit.json").read_text(encoding="utf-8"))["splits"]
    source_rows = verified_rows(args.source_dir, source_meta["inputs"]["train"],
                                ["question", "interview_answer", "clarity_label"])
    target_train = verified_rows(args.target_dir, target_meta["train"], ["question", "sentence", "label"])
    target_eval = verified_rows(args.target_dir, target_meta["validation"], ["idx", "question", "sentence", "label"])
    x_source = [(r["question"], r["interview_answer"]) for r in source_rows]
    x_target = [(r["question"], r["sentence"]) for r in target_train]
    x_eval = [(r["question"], r["sentence"]) for r in target_eval]
    y_source = [r["clarity_label"] for r in source_rows]
    y_target = [r["label"] for r in target_train]
    gold = [r["label"] for r in target_eval]
    if set(y_target) != set(TARGET_LABELS) or set(gold) != set(TARGET_LABELS):
        raise ValueError("QNLI splits must expose both binary label values")
    print(f"QEvasion train={len(x_source)} | QNLI train={len(x_target)} | QNLI validation={len(x_eval)}")
    print(f"Direct output mapping: {MAPPING}")

    scores, predictions = {}, {}

    def record(name, values, fit_seconds=None):
        report = classification_report(gold, values, labels=TARGET_LABELS,
                                       target_names=LABEL_NAMES, zero_division=0, output_dict=True)
        scores[name] = {
            "accuracy": accuracy_score(gold, values),
            "macro_f1": f1_score(gold, values, labels=TARGET_LABELS, average="macro", zero_division=0),
            "per_class": {key: report[key] for key in LABEL_NAMES},
            "confusion_matrix": confusion_matrix(gold, values, labels=TARGET_LABELS).tolist(),
            "fit_seconds": fit_seconds,
        }
        predictions[name] = values
        print(f"{name}: Accuracy={scores[name]['accuracy']:.4f} Macro-F1={scores[name]['macro_f1']:.4f}", flush=True)

    def persist():
        summary = {
            "source": "ailsntua/QEvasion train", "target": "nyu-mll/glue:qnli",
            "evaluation_split": "validation", "rows": {"source_train": len(x_source),
                "target_train": len(x_target), "target_eval": len(x_eval)},
            "direct_label_mapping": MAPPING, "target_labels": dict(zip(TARGET_LABELS, LABEL_NAMES)),
            "target_inputs": {key: target_meta[key]["sha256"] for key in ("train", "validation")},
            "configuration": {"seed": SEED, "cpu_threads": args.threads, "max_wordpieces_per_text": MAX_LENGTH,
                              "tfidf_ngrams": [1, 2], "min_df": 2, "lr_c": 1.0, "model": MODEL_ID,
                              "embedding_seconds": encoding_seconds},
            "scores": scores,
        }
        path = out / "qnli_transfer.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(path)
        with (out / "qnli_transfer_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["qnli_idx", "gold", *predictions])
            for i, row in enumerate(target_eval):
                writer.writerow([row["idx"], gold[i], *[int(values[i]) for values in predictions.values()]])

    encoding_seconds = None
    record("qnli_majority", [max(TARGET_LABELS, key=y_target.count)] * len(gold))
    start = perf_counter()
    source_a = fit_a(x_source, y_source)
    fit_time = perf_counter()-start
    record("a_direct", [MAPPING[label] for label in source_a.predict(texts(x_eval))], fit_time)
    start = perf_counter()
    target_a = fit_a(x_target, y_target)
    fit_time = perf_counter()-start
    record("a_adapted", target_a.predict(texts(x_eval)), fit_time)
    del source_a, target_a
    persist()

    model_file, token_file = (args.model_dir / name for name in ("model.onnx", "tokenizer.json"))
    if checksum(model_file) != source_meta["onnx_sha256"] or checksum(token_file) != source_meta["tokenizer_sha256"]:
        raise ValueError("MiniLM model/tokenizer differs from source baseline B")
    tokenizer = Tokenizer.from_file(str(token_file))
    tokenizer.enable_truncation(max_length=MAX_LENGTH, direction="right")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    prefix = source_meta["onnx_sha256"] + source_meta["tokenizer_sha256"] + str(MAX_LENGTH)

    def cache(pairs, name, file_hash):
        from hashlib import sha256
        key = sha256((prefix + file_hash + name).encode()).hexdigest()
        return features_for(pairs, name, tokenizer, session, args.cache_dir, key)

    source_features = cache(x_source, "qevasion_train", source_meta["inputs"]["train"]["sha256"])
    eval_features = cache(x_eval, "qnli_validation", target_meta["validation"]["sha256"])
    start_fit = perf_counter()
    source_b = fit_b(source_features, y_source)
    fit_time = perf_counter()-start_fit
    record("b_direct", [MAPPING[label] for label in source_b.predict(eval_features)], fit_time)
    persist()
    target_features = cache(x_target, "qnli_train", target_meta["train"]["sha256"])
    encoding_seconds = perf_counter()-start-fit_time
    start_fit = perf_counter()
    adapted_b = fit_b(target_features, y_target)
    fit_time = perf_counter()-start_fit
    record("b_adapted", adapted_b.predict(eval_features), fit_time)
    persist()


if __name__ == "__main__":
    main()

