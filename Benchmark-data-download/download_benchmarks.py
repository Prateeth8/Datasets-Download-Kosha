#!/usr/bin/env python3
"""Download VIO benchmark data (stdlib only, resumable, MD5-verified).

a) EuRoC MAV - Machine Hall sequences (machine_hall.zip, ~12.7 GB)
   + calibration datasets (calibration_datasets.zip, ~4.4 GB)
   Source: ETH Research Collection, doi:10.3929/ethz-b-000690084
   (the old robotics.ethz.ch/~asl-datasets links are dead).

b) TUM VI - outdoor sequences (EuRoC export, 512x512, default outdoors1+2, ~30 GB)
   + calibration sequences calib-cam1 / calib-imu1 (~0.9 GB)
   Source: https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset

Usage:
    python3 download_benchmarks.py                    # everything
    python3 download_benchmarks.py --only euroc
    python3 download_benchmarks.py --only tum --tum-seqs 4 8
    python3 download_benchmarks.py --dry-run          # list files + sizes only
    python3 download_benchmarks.py --extract          # also unpack archives

Interrupted downloads resume on the next run (.part files + HTTP Range).
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

EUROC_DIR = Path("/workspace/prateeth/euroc-mav-hall")
TUM_DIR = Path("/workspace/prateeth/tum-vi-outdoor")

# ETH Research Collection (DSpace) bitstreams: name -> (uuid, md5)
EUROC_API = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/{}/content"
EUROC_FILES = {
    "machine_hall.zip": ("7b2419c1-62b5-4714-b7f8-485e5fe3e5fe", "363f5c2502b469cdd97ef85997714806"),
    "calibration_datasets.zip": ("5732e864-10f1-49e7-befb-669ee29ff770", "be0b53d38df53cfab699a795f31dbc7b"),
}

TUM_BASE = "https://cdn2.vision.in.tum.de/tumvi/exported/euroc/{res}_16/dataset-{name}_{res}_16.tar"
TUM_CALIB = ["calib-cam1", "calib-imu1"]

UA = "Mozilla/5.0 (benchmark-downloader)"
CHUNK = 4 * 1024 * 1024
RETRIES = 20


def _open(url, start=0):
    headers = {"User-Agent": UA}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def remote_size(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    if n:
        return int(n)
    # Some servers (ETH DSpace) omit the length on HEAD: ask for 1 byte instead.
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range", "")
    tail = cr.rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else None


def fetch_text(url):
    with _open(url) as r:
        return r.read().decode()


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _progress(name, done, total, t0, base):
    elapsed = max(time.time() - t0, 1e-6)
    speed = (done - base) / elapsed
    if total:
        eta = (total - done) / speed if speed > 0 else 0
        msg = (f"\r  {name}: {done / 1e9:6.2f}/{total / 1e9:.2f} GB "
               f"({100 * done / total:5.1f}%)  {speed / 1e6:6.1f} MB/s  ETA {eta / 60:5.1f} min")
    else:
        msg = f"\r  {name}: {done / 1e9:6.2f} GB  {speed / 1e6:6.1f} MB/s"
    sys.stdout.write(msg)
    sys.stdout.flush()


def download(url, dest, md5=None):
    """Download url -> dest with resume + retries. Returns True on success."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    total = remote_size(url)

    if dest.exists():
        if total is None or dest.stat().st_size == total:
            print(f"  {dest.name}: already downloaded, skipping")
            return True
        print(f"  {dest.name}: size mismatch, re-downloading")
        dest.unlink()

    free = shutil.disk_usage(dest.parent).free
    have = part.stat().st_size if part.exists() else 0
    if total and free < total - have:
        print(f"  {dest.name}: NOT ENOUGH DISK SPACE "
              f"(need {(total - have) / 1e9:.1f} GB, free {free / 1e9:.1f} GB)")
        return False

    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if total and have >= total:
            break
        try:
            with _open(url, have) as r:
                if have and r.status != 206:  # server ignored Range -> restart
                    have = 0
                t0, done, last = time.time(), have, 0.0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        block = r.read(CHUNK)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if time.time() - last > 1:
                            _progress(dest.name, done, total, t0, have)
                            last = time.time()
                _progress(dest.name, done, total, t0, have)
                print()
            if total is None or part.stat().st_size >= total:
                break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            wait = min(60, 5 * attempt)
            print(f"\n  {dest.name}: {e} - retry {attempt}/{RETRIES} in {wait}s")
            time.sleep(wait)
    else:
        print(f"  {dest.name}: FAILED after {RETRIES} attempts (re-run to resume)")
        return False

    if md5:
        print(f"  {dest.name}: verifying MD5 ...", end=" ", flush=True)
        got = md5sum(part)
        if got != md5.lower():
            print(f"MISMATCH (expected {md5}, got {got}); deleting corrupt file")
            part.unlink()
            return False
        print("ok")
    part.rename(dest)
    return True


def extract(archive):
    archive = Path(archive)
    out = archive.parent
    marker = out / f".{archive.name}.extracted"
    if marker.exists():
        return
    print(f"  extracting {archive.name} ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
    marker.touch()


def build_jobs(args):
    """-> list of (url, dest, md5 or None, md5_url or None)"""
    jobs = []
    if args.only in (None, "euroc"):
        for name, (uuid, md5) in EUROC_FILES.items():
            if args.no_calib and name.startswith("calibration"):
                continue
            jobs.append((EUROC_API.format(uuid), args.euroc_dir / name, md5, None))
    if args.only in (None, "tum"):
        names = [f"outdoors{i}" for i in args.tum_seqs]
        if not args.no_calib:
            names += TUM_CALIB
        for n in names:
            url = TUM_BASE.format(res=args.tum_res, name=n)
            jobs.append((url, args.tum_dir / url.rsplit("/", 1)[1], None, url + ".md5"))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["euroc", "tum"], help="download just one benchmark")
    p.add_argument("--euroc-dir", type=Path, default=EUROC_DIR)
    p.add_argument("--tum-dir", type=Path, default=TUM_DIR)
    p.add_argument("--tum-seqs", type=int, nargs="+", default=[1, 2], choices=range(1, 9),
                   metavar="N", help="TUM VI outdoor sequence numbers 1-8 (default: 1 2)")
    p.add_argument("--tum-res", choices=["512", "1024"], default="512",
                   help="TUM VI image resolution (default: 512)")
    p.add_argument("--no-calib", action="store_true", help="skip calibration data")
    p.add_argument("--extract", action="store_true", help="unpack archives after download")
    p.add_argument("--dry-run", action="store_true", help="only list files and sizes")
    args = p.parse_args()

    jobs = build_jobs(args)

    if args.dry_run:
        total = 0
        for url, dest, _, _ in jobs:
            n = remote_size(url) or 0
            total += n
            print(f"{n / 1e9:7.2f} GB  {dest}\n            <- {url}")
        print(f"{total / 1e9:7.2f} GB  total")
        return 0

    failed = []
    for url, dest, md5, md5_url in jobs:
        print(f"[{dest.parent.name}] {dest.name}")
        try:
            if md5_url and not dest.exists():
                try:
                    md5 = fetch_text(md5_url).split()[0]
                except Exception as e:  # checksum file is optional
                    print(f"  (no MD5 available: {e})")
            ok = download(url, dest, md5)
            if ok and args.extract:
                extract(dest)
        except Exception as e:
            print(f"  ERROR: {e}")
            ok = False
        if not ok:
            failed.append(dest.name)

    if failed:
        print("\nFAILED: " + ", ".join(failed) + "\nRe-run the script to resume.")
        return 1
    print("\nAll downloads complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
