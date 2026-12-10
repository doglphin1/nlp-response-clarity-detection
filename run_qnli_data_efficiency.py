"""Compare how A and B improve with more labeled QNLI training data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from run_baseline_b import MAX_LENGTH
from run_qnli_transfer import fit_a, fit_b, texts, verified_rows

RATIOS = (0.10, 0.30)
SEEDS = (42, 43, 44)
LABELS = (0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=Path("data/qnli"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=Path("work/transfer_cache"))
    args = parser.parse_args()
    out = args.output_dir
    transfer = json.loads((out / "qnli_transfer.json").read_text(encoding="utf-8"))
    source = json.loads((out / "qevasion_baseline_b.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "qnli_audit.json").read_text(encoding="utf-8"))["splits"]
    prefix = source["onnx_sha256"] + source["tokenizer_sha256"] + str(MAX_LENGTH)

    def load_split(name):
        metadata = audit[name]
        if transfer["target_inputs"][name] != metadata["sha256"]:
            raise ValueError(f"{name} differs from full-data transfer run")
        rows = verified_rows(args.target_dir, metadata, ["question", "sentence", "label"])
        key = sha256((prefix + metadata["sha256"] + "qnli_" + name).encode()).hexdigest()[:20]
        features = np.load(args.cache_dir / f"qnli_{name}_{key}.npy", mmap_mode="r", allow_pickle=False)
        y = np.asarray([row["label"] for row in rows])
        if features.shape != (len(rows), 768) or set(y) != set(LABELS):
            raise ValueError(f"Unexpected shape or labels in {name}")
        return [(row["question"], row["sentence"]) for row in rows], y, features

    train, y_train, train_features = load_split("train")
    evaluate, y_eval, eval_features = load_split("validation")
    eval_texts = texts(evaluate)
    print(f"QNLI train={len(train)}; fixed validation={len(evaluate)}", flush=True)
    runs = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        shuffled_by_label = [rng.permutation(np.flatnonzero(y_train == label)) for label in LABELS]
        for ratio in RATIOS:
            indices = np.sort(np.concatenate([values[:round(len(values)*ratio)] for values in shuffled_by_label]))
            a = fit_a([train[i] for i in indices], y_train[indices])
            b = fit_b(train_features[indices], y_train[indices])
            entry = {
                "ratio": ratio, "seed": seed, "n_train": len(indices),
                "class_counts": {str(label): int(np.count_nonzero(y_train[indices] == label)) for label in LABELS},
                "indices_sha256": sha256(indices.astype("<i8").tobytes()).hexdigest(),
            }
            for model, prediction in (("A", a.predict(eval_texts)), ("B", b.predict(eval_features))):
                entry[model] = {
                    "accuracy": accuracy_score(y_eval,prediction),
                    "macro_f1": f1_score(y_eval,prediction,labels=LABELS,average="macro",zero_division=0),
                }
            runs.append(entry)
            print(f"{ratio:.0%} seed={seed} n={len(indices)} "
                  f"A Macro-F1={entry['A']['macro_f1']:.4f} B Macro-F1={entry['B']['macro_f1']:.4f}", flush=True)
    summary = []
    for ratio in (*RATIOS, 1.0):
        group = [run for run in runs if run["ratio"] == ratio]
        item = {"ratio": ratio, "n_train": group[0]["n_train"] if group else len(train), "n_runs": len(group) or 1}
        for model in ("A","B"):
            full = transfer["scores"][f"{model.lower()}_adapted"]
            scores = {}
            for metric in ("accuracy","macro_f1"):
                values = [r[model][metric] for r in group] or [full[metric]]
                scores[metric] = {"mean": mean(values), "sd": stdev(values) if len(values)>1 else None}
            item[model] = scores
        summary.append(item)
        print(f"{ratio:.0%} summary n={item['n_train']} runs={item['n_runs']} "
              f"A Macro-F1={item['A']['macro_f1']['mean']:.4f} B Macro-F1={item['B']['macro_f1']['mean']:.4f}",flush=True)
    result = {"source": "nyu-mll/glue:qnli", "evaluation_split":"validation",
              "evaluation_rows":len(evaluate),"hashes":transfer["target_inputs"],
              "subset_seeds":SEEDS, "subset_policy":"shared nested per-label prefixes, nearest integer count per label",
              "full_data_policy":"reuse verified A/B target adaptation results on all labeled train rows",
              "runs":runs, "summary":summary}
    (out/"qnli_data_efficiency.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

