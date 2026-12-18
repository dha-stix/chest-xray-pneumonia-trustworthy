"""
Download the public data this project uses into data/.
Files that are already present and pass their checksum are skipped, so it is safe to re-run.

Run:  python download_data.py
"""
from pathlib import Path
import hashlib
import shutil
import time
import urllib.request
import zipfile

DATA = Path(__file__).resolve().parent / "data"

FILES = [
    # (file name, url, sha256 or None)
    ("pneumoniamnist_128.npz",
     "https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1",
     "a03c2ecea389a0ee449ebffe1e07171ca3dab488f6e04919f94ac83f5e7af25b"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 6):
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "imaging-portfolio-downloader"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(tmp, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dest)
            return
        except Exception as e:  # network hiccups are common on large files: resume
            print(f"   attempt {attempt} failed ({e}); retrying ...")
            time.sleep(3 * attempt)
    raise RuntimeError(f"could not download {url}")


def main():
    DATA.mkdir(exist_ok=True)
    for name, url, digest in FILES:
        dest = DATA / name
        if dest.exists() and (digest is None or sha256(dest) == digest):
            print(f"ok       {name}")
            continue
        print(f"download {name} ...", flush=True)
        dest.unlink(missing_ok=True)
        download(url, dest)
        if digest and sha256(dest) != digest:
            raise RuntimeError(f"checksum mismatch for {name}: delete it and re-run")
        print(f"ok       {name}")

    print(f"All data ready in {DATA}")


if __name__ == "__main__":
    main()
