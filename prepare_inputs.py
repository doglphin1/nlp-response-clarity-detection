"""Download and verify the public inputs used by the submitted runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "https://huggingface.co"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download(item, base_url):
    path = ROOT / item["path"]
    expected = item["sha256"]
    if path.exists():
        if checksum(path) == expected:
            print(f"Verified existing: {item['path']}", flush=True)
            return
        raise ValueError(f"Existing file differs: {path}. Move it aside before retrying.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    url = base_url + item["url_path"]
    try:
        request = Request(url, headers={"User-Agent": "qevasion-qnli-experiment/1.0"})
        with urlopen(request, timeout=90) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if checksum(pending) != expected:
            raise ValueError(f"SHA-256 differs from the experimental input: {url}")
        pending.replace(path)
        print(f"Downloaded and verified: {item['path']}", flush=True)
    except Exception:
        pending.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="Optional Hugging Face-compatible host; files must pass the same checksum")
    args = parser.parse_args()
    items = json.loads((ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(lambda item: download(item, args.host.rstrip("/")), items):
            pass


if __name__ == "__main__":
    main()

