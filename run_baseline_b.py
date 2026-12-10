"""Evaluate frozen all-MiniLM-L6-v2 question/answer features on QEvasion."""
import argparse
from pathlib import Path
import csv
from hashlib import sha256, file_digest
import json
import platform
from time import perf_counter

import numpy as np
import onnxruntime as ort
from pyarrow.parquet import read_table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tokenizers import Tokenizer

from run_baseline_a import FIELDS, LABELS, SEED

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256
BATCH_SIZE = 16


def encode(texts, tokenizer, session, field):
    unique = sorted(set(texts), key=lambda text: (len(text), text))
    index = {text: i for i, text in enumerate(unique)}
    embeddings = np.empty((len(unique), 384), dtype=np.float32)
    input_names = [spec.name for spec in session.get_inputs()]
    for start in range(0, len(unique), BATCH_SIZE):
        batch = tokenizer.encode_batch(unique[start:start + BATCH_SIZE])
        mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
        arrays = {"input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                  "attention_mask": mask,
                  "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64)}
        hidden = session.run(["last_hidden_state"], {name: arrays[name] for name in input_names})[0]
        pooled = (hidden * mask[:, :, None].astype(hidden.dtype)).sum(axis=1) / mask.sum(axis=1)[:, None]
        normalized = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        embeddings[start:start + len(batch)] = normalized
        if start % (BATCH_SIZE * 20) == 0 or start + len(batch) == len(unique):
            print(f"{field}: {start + len(batch)}/{len(unique)} unique texts", flush=True)
    return embeddings[[index[text] for text in texts]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--model-dir", type=Path, default=Path("models/minilm"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    a_path = args.output_dir / "qevasion_baseline_a.json"
    a = json.loads(a_path.read_text(encoding="utf-8"))
    rows = {}
    for split in ("train", "test"):
        expected = a["inputs"][split]
        path = args.data_dir / expected["file"]
        if sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"{split} data differs from baseline A")
        rows[split] = read_table(path, columns=list(FIELDS)).to_pylist()
    train, test = rows["train"], rows["test"]
    print(f"QEvasion official split: train={len(train)}, test={len(test)}", flush=True)
    print("Labels: " + ", ".join(LABELS), flush=True)
    model_path = args.model_dir / "model.onnx"
    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=MAX_LENGTH, direction="right")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    print(f"{MODEL_ID}, {session.get_providers()}, max_length={MAX_LENGTH}", flush=True)
    raw_lengths = {}
    check_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    check_tokenizer.no_truncation()
    check_tokenizer.no_padding()
    for split, split_rows in rows.items():
        raw_lengths[split] = {}
        for field in ("question", "interview_answer"):
            # The backend reports lengths before truncation, including special tokens.
            lengths = [len(item.ids) for item in check_tokenizer.encode_batch([row[field] for row in split_rows])]
            raw_lengths[split][field] = {"over_max_length": sum(n > MAX_LENGTH for n in lengths),
                                         "rows": len(lengths), "max_wordpieces": max(lengths)}
    start = perf_counter()
    all_rows = train + test
    question = encode([row["question"] for row in all_rows], tokenizer, session, "question")
    answer = encode([row["interview_answer"] for row in all_rows], tokenizer, session, "answer")
    features = np.concatenate((question, answer), axis=1)
    embedding_seconds = perf_counter() - start
    if features.shape != (len(all_rows), 768) or not np.isfinite(features).all():
        raise ValueError("Unexpected embedding dimensions or non-finite features")
    y_train = [row["clarity_label"] for row in train]
    y_test = [row["clarity_label"] for row in test]
    start = perf_counter()
    classifier = LogisticRegression(max_iter=1000, random_state=SEED)
    classifier.fit(features[:len(train)], y_train)
    fit_seconds = perf_counter() - start
    p_test = classifier.predict(features[len(train):])
    probs = classifier.predict_proba(features[len(train):])
    per_class = classification_report(y_test, p_test, labels=LABELS, zero_division=0, output_dict=True)
    with model_path.open("rb") as stream:
        model_hash = file_digest(stream, "sha256").hexdigest()
    result = {
        "model_id": MODEL_ID, "onnx_sha256": model_hash, "tokenizer_sha256": sha256(tokenizer_path.read_bytes()).hexdigest(),
        "device": session.get_providers(), "platform": platform.platform(), "onnxruntime_version": ort.__version__,
        "inputs": a["inputs"], "labels": LABELS, "split": "official", "seed": SEED,
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "threads": args.threads,
        "feature_dim": 768, "embedding_seconds": embedding_seconds, "fit_seconds": fit_seconds,
        "truncation": raw_lengths,
        "accuracy": accuracy_score(y_test, p_test),
        "macro_f1": f1_score(y_test, p_test, labels=LABELS, average="macro", zero_division=0),
        "per_class": {key: per_class[key] for key in LABELS},
        "confusion_matrix": confusion_matrix(y_test, p_test, labels=LABELS).tolist(),
    }
    (args.output_dir / "qevasion_baseline_b.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "qevasion_baseline_b_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "gold", "baseline_b_prediction", *[f"p_{label}" for label in classifier.classes_]])
        for i, (gold, pred, row_probs) in enumerate(zip(y_test, p_test, probs)):
            writer.writerow([i, gold, pred, *row_probs])
    print(f"Baseline B: Accuracy={result['accuracy']:.4f} Macro-F1={result['macro_f1']:.4f}")
    print(f"Encoding={embedding_seconds:.2f}s LR_fit={fit_seconds:.2f}s")
    print("Confusion matrix (rows=gold, columns=predicted):")
    for row in result["confusion_matrix"]:
        print(row)


if __name__ == "__main__":
    main()

