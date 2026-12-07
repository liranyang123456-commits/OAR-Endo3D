"""Fetch the fixed C3VD v1 benchmark frames and labels from a public mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import urlopen

from c3vd import split_frames


MIRROR = "https://huggingface.co/datasets/BeileiCui/C3VD"
SEQUENCES = {"cecum_t1_a": 276, "cecum_t2_a": 370, "trans_t1_a": 61, "trans_t2_b": 103, "sigmoid_t3_b": 536}
EXTENSION = {"desc_t4_a_down": 74, "trans_t3_b": 214}


def verification_ids(train, test):
    sampled = sorted(train + test)
    gaps = [(a + b) // 2 for a, b in zip(sampled, sampled[1:]) if b - a >= 2]
    # Fixed time-stratified extra observations, without reading any labels.
    return [gaps[(2 * i + 1) * len(gaps) // 16] for i in range(8)] if len(gaps) >= 8 else gaps


def fetch(root, sequence, revision, verification_only=False):
    count = (SEQUENCES | EXTENSION)[sequence]
    train, test = split_frames(range(count), 17, 0, count - 1)
    frames = sorted(train + test)
    folder = root / sequence
    folder.mkdir(parents=True, exist_ok=True)
    if verification_only:
        names = [f"{i:04d}_color.png" for i in verification_ids(train, test)]
    else:
        names = ["pose.txt", "coverage_mesh.obj"]
        names.extend(f"{i:04d}_{suffix}" for i in frames for suffix in ("color.png", "depth.tiff"))

    def download(name):
        path = folder / name
        if path.is_file() and path.stat().st_size > 100:
            return
        url = f"{MIRROR}/resolve/{revision}/{sequence}/{name}?download=true"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=60) as response:
                    content = response.read()
                    if len(content) < 100 or "text/html" in response.headers.get("Content-Type", ""):
                        raise IOError(f"Unexpected response for {url}")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(content)
                tmp.replace(path)
                return
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(download, names))
    (folder / "study_source.json").write_text(json.dumps({
        "mirror": MIRROR, "revision": revision, "train_ids": train, "test_ids": test,
        "verification_ids": verification_ids(train, test) if verification_only else [],
    }, indent=2) + "\n")
    print(sequence, train, test, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sequences", nargs="+", choices=tuple(SEQUENCES | EXTENSION))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--verification-only", action="store_true")
    args = parser.parse_args()
    for sequence in args.sequences:
        fetch(args.root, sequence, args.revision, args.verification_only)
