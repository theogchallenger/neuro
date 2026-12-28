#!/usr/bin/env python3
"""Download the LoCoMo-10 dataset used by harness.py.

Source: snap-research/locomo, data/locomo10.json (10 conversations, 1,986 questions).
The file is 2.8 MB; it is fetched rather than committed.
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEST = Path(__file__).resolve().parent / "data" / "locomo10.json"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}\n        -> {DEST}")
    urllib.request.urlretrieve(URL, DEST)
    size = DEST.stat().st_size
    print(f"done: {size:,} bytes")
    if size < 1_000_000:
        sys.exit("unexpectedly small file - check the URL")


if __name__ == "__main__":
    main()
