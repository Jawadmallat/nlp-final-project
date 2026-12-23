"""Download every dataset, pinned to a fixed revision and checked with SHA-256.

Usage: python data/scripts/download_data.py
"""
import hashlib
import io
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "raw"
STSB = ("https://huggingface.co/datasets/mteb/stsbenchmark-sts/resolve/"
        "96943a16ea6a35129e253c659081cb59daf81b30")
PAWS = ("https://huggingface.co/datasets/google-research-datasets/paws/resolve/"
        "161ece9501cf0a11f3e48bd356eaa82de46d6a09")
ESNLI = ("https://raw.githubusercontent.com/OanaMariaCamburu/e-SNLI/"
         "7b585a3f077fdea899780eb0473940522ae44a2e/dataset")
# The official SemEval server no longer answers, so its files come from the Internet Archive.
ISTS = ("https://web.archive.org/web/20191125181432id_/"
        "http://alt.qcri.org/semeval2016/task2/data/uploads")

# (target path below data/raw, url, sha256); archives are unpacked into the target folder
FILES = [
    ("stsb/train.jsonl.gz", f"{STSB}/train.jsonl.gz",
     "a65b4c9e9b1e7a8f784b0099cba2d5db046d6763e63cccb1286e1eaada24db63"),
    ("stsb/validation.jsonl.gz", f"{STSB}/validation.jsonl.gz",
     "e2cf5a5881c37c44d5de5c5b390834585234acdab4e6e08071c474bf00157783"),
    ("stsb/test.jsonl.gz", f"{STSB}/test.jsonl.gz",
     "524a75137d413dbfc40c3e84905f733714232647c3848521acb6bc375b834e1c"),
    ("sick", "https://zenodo.org/api/records/2787612/files/SICK.zip/content",
     "da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912"),
    ("paws/test.parquet", f"{PAWS}/labeled_final/test-00000-of-00001.parquet",
     "ae342ff12bb84b84b95f468abf5db6cb7c7bd578271299fe9c99be75b8132f4d"),
    ("esnli/test.csv", f"{ESNLI}/esnli_test.csv",
     "9269aa8075dbfed0fa8a5012eb2ac9c18a92be139671f05df897f69092592927"),
    ("ists/test", f"{ISTS}/test_goldstandard.tar.gz",
     "2a08d42c343b2da71a72403a4b0a12f47ffe69b1dafcd24a3dd33da58f0fc9a7"),
    ("ists/train", f"{ISTS}/train_2015_10_22.utf-8.tar.gz",
     "b19f7295bdffc87cc87ed8f0c2191465d5625e8eb762da0c9a622624d400742f"),
    ("ists/train_students", f"{ISTS}/train_students_answers_2015_10_27.utf-8.tar.gz",
     "568c5c63532ce4b44fc3231ea1bca385380e9cc913896b3141890591f8966a38"),
]


def fetch(target: str, url: str, sha256: str) -> str:
    """Download one file (or archive), verify its checksum and store it."""
    path = RAW / target
    if path.exists():
        return f"{target}: already present"
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != sha256:
        raise ValueError(f"{target}: checksum mismatch, got {digest}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if url.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
            archive.extractall(path, filter="data")
    elif target == "sick":
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(path)
    else:
        path.write_bytes(response.content)
    return f"{target}: {len(response.content) / 1e6:.2f} MB"


def main() -> None:
    """Download all files in parallel and report any failure."""
    failed = False
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (target, *_), job in [(f, pool.submit(fetch, *f)) for f in FILES]:
            try:
                print(job.result())
            except (requests.RequestException, ValueError) as error:
                failed = True
                print(f"FAILED {target}: {error}", file=sys.stderr)
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
