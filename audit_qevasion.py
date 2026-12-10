"""Audit the official QEvasion splits in the Hugging Face Dataset Viewer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "ailsntua/QEvasion"
FIELDS = ("question", "interview_answer", "clarity_label", "evasion_label", "url", "title", "date")


def fetch_split(split):
    rows = []
    while True:
        query = urlencode({"dataset": DATASET, "config": "default", "split": split,
                           "offset": len(rows), "length": 100})
        with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=30) as response:
            page = json.load(response)
        batch = page["rows"]
        if page.get("partial") or not batch:
            raise ValueError(f"Incomplete dataset response for {split}")
        for item in batch:
            if item["row_idx"] != len(rows):
                raise ValueError(f"Unexpected row index in {split}: {item['row_idx']}")
            rows.append(item["row"])
        if len(rows) == page["num_rows_total"]:
            return rows


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).casefold().split())


def stats(rows):
    missing = {field: sum(not normalize(row[field]) for row in rows) for field in FIELDS}
    pairs = Counter((normalize(row["question"]), normalize(row["interview_answer"]))
                    for row in rows if normalize(row["question"]) and normalize(row["interview_answer"]))
    urls = Counter(normalize(row["url"]).rstrip("/") for row in rows if normalize(row["url"]))
    title_dates = Counter((normalize(row["title"]), str(row["date"])[:10])
                          for row in rows if normalize(row["title"]) and normalize(row["date"]))
    summary = {
        "rows": len(rows),
        "clarity_labels": dict(Counter(row["clarity_label"] for row in rows if normalize(row["clarity_label"]))),
        "evasion_labels": dict(Counter(row["evasion_label"] for row in rows if normalize(row["evasion_label"]))),
        "missing_or_blank": missing,
        "duplicate_pair_extra_rows": sum(count - 1 for count in pairs.values()),
        "distinct_interview_urls": len(urls),
        "distinct_title_date_keys": len(title_dates),
    }
    return summary, (pairs, urls, title_dates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional JSON with train and test row lists")
    parser.add_argument("--parquet-dir", type=Path, help="Directory containing the official train and test Parquet files")
    parser.add_argument("--output", type=Path, default=Path("results/qevasion_audit.json"))
    args = parser.parse_args()
    splits = ("train", "test")
    if args.parquet_dir and args.input:
        parser.error("Use only one of --parquet-dir and --input")
    if args.parquet_dir:
        from pyarrow.parquet import read_table

        data = {
            split: read_table(
                args.parquet_dir / f"{split}-00000-of-00001.parquet", columns=list(FIELDS)
            ).to_pylist()
            for split in splits
        }
    elif args.input:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    else:
        data = {split: fetch_split(split) for split in splits}
    train, train_keys = stats(data["train"])
    test, test_keys = stats(data["test"])
    overlap = {}
    for name, left, right in zip(("normalized_pairs", "interview_urls", "title_date"), train_keys, test_keys):
        shared = left.keys() & right.keys()
        overlap[name] = {"shared_keys": len(shared), "train_rows": sum(left[key] for key in shared),
                         "test_rows": sum(right[key] for key in shared)}
    result = {"dataset": DATASET, "train": train, "test": test, "cross_split": overlap}
    output = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()


