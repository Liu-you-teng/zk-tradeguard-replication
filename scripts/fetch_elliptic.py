#!/usr/bin/env python3
"""Obtain the Elliptic Data Set (Weber et al., 2019) and verify it before any experiment reads it.

The data set is not redistributed in this repository. It is fetched from the PyTorch Geometric
mirror (the same source used for the reported results) or linked from a local copy.

Verification
  1. Structure: row counts, column count, class counts and time-step range, checked against
     the published description of the data set (independent of any file hash).
  2. Integrity: SHA-256 of each file against reference/elliptic.sha256, when that file exists.

Usage
  python3 scripts/fetch_elliptic.py                      download if missing, then verify
  python3 scripts/fetch_elliptic.py --from DIR           link files from an existing local copy
  python3 scripts/fetch_elliptic.py --write-sums         record SHA-256 of the verified files
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "exp1_ai_aml" / "data" / "elliptic"
SUMS = ROOT / "reference" / "elliptic.sha256"
MIRROR = "https://data.pyg.org/datasets/elliptic"
FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")

# Published structure of the Elliptic Data Set (Weber et al., 2019).
N_NODES, N_EDGES, N_COLS = 203_769, 234_355, 167          # txId, time step, 165 features
N_ILLICIT, N_LICIT, N_UNKNOWN = 4_545, 42_019, 157_205
N_STEPS = 49

FAILS = []


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)
    if tag == "FAIL":
        FAILS.append(msg)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def is_numeric_row(cells):
    try:
        [float(c) for c in cells]
        return True
    except ValueError:
        return False


def read_rows(path):
    """Yield data rows as lists of strings, skipping a header row if present."""
    with open(path, "r", encoding="utf-8", errors="strict") as fh:
        first = fh.readline().rstrip("\r\n").split(",")
        if path.name == "elliptic_txs_classes.csv":
            has_header = first[0].strip().lower() == "txid"
        else:
            has_header = not is_numeric_row(first)
        if not has_header:
            yield first
        for line in fh:
            line = line.rstrip("\r\n")
            if line:
                yield line.split(",")


def download(name):
    url = f"{MIRROR}/{name}.zip"
    tmp = DEST / f"{name}.zip.part"
    say("INFO", f"downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    with zipfile.ZipFile(tmp) as zf:
        members = [m for m in zf.namelist() if m.endswith(name)]
        if not members:
            tmp.unlink()
            raise RuntimeError(f"{name} not found inside {url}")
        with zf.open(members[0]) as src, open(DEST / f"{name}.part", "wb") as out:
            shutil.copyfileobj(src, out)
    tmp.unlink()
    os.replace(DEST / f"{name}.part", DEST / name)


def link_from(src_dir, copy):
    src_dir = Path(src_dir).expanduser().resolve()
    for name in FILES:
        src = src_dir / name
        if not src.is_file():
            say("FAIL", f"{src} not found")
            continue
        dst = DEST / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            shutil.copy2(src, dst)
            say("INFO", f"copied {name} from {src_dir}")
        else:
            dst.symlink_to(src)
            say("INFO", f"linked {name} -> {src}")


def check_structure():
    feat, cls, edge = (DEST / f for f in FILES)

    ids, steps, n, ncols = set(), set(), 0, set()
    for row in read_rows(feat):
        n += 1
        ncols.add(len(row))
        ids.add(row[0])
        steps.add(int(float(row[1])))
    ok = n == N_NODES and ncols == {N_COLS} and len(ids) == N_NODES and steps == set(range(1, N_STEPS + 1))
    say("PASS" if ok else "FAIL",
        f"{feat.name}: {n:,} rows, {sorted(ncols)} columns, {len(ids):,} unique txId, time steps "
        f"{min(steps)}-{max(steps)} (expected {N_NODES:,} rows, {N_COLS} columns, steps 1-{N_STEPS})")

    counts, n_cls, unknown_ids = {}, 0, 0
    for row in read_rows(cls):
        n_cls += 1
        counts[row[1].strip()] = counts.get(row[1].strip(), 0) + 1
        if row[0] not in ids:
            unknown_ids += 1
    ok = (n_cls == N_NODES and counts.get("1") == N_ILLICIT and counts.get("2") == N_LICIT
          and counts.get("unknown") == N_UNKNOWN and unknown_ids == 0)
    say("PASS" if ok else "FAIL",
        f"{cls.name}: {n_cls:,} rows; illicit {counts.get('1', 0):,}, licit {counts.get('2', 0):,}, "
        f"unknown {counts.get('unknown', 0):,}; ids not in features {unknown_ids} "
        f"(expected {N_ILLICIT:,} / {N_LICIT:,} / {N_UNKNOWN:,})")

    n_e, dangling = 0, 0
    for row in read_rows(edge):
        n_e += 1
        if row[0] not in ids or row[1] not in ids:
            dangling += 1
    ok = n_e == N_EDGES and dangling == 0
    say("PASS" if ok else "FAIL", f"{edge.name}: {n_e:,} edges, {dangling} endpoints outside features (expected {N_EDGES:,}, 0)")


def check_sums(write):
    digests = {name: sha256(DEST / name) for name in FILES}
    if write:
        SUMS.parent.mkdir(parents=True, exist_ok=True)
        SUMS.write_text("".join(f"{digests[n]}  {n}\n" for n in FILES), encoding="utf-8")
        say("INFO", f"recorded SHA-256 of {len(FILES)} files in {SUMS.relative_to(ROOT)}")
        return
    if not SUMS.exists():
        say("WARN", f"{SUMS.relative_to(ROOT)} not present; integrity rests on the structural checks above")
        for n in FILES:
            say("INFO", f"sha256 {digests[n]}  {n}")
        return
    ref = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            ref[n.strip()] = h.lower()
    for n in FILES:
        if n not in ref:
            say("FAIL", f"{n}: no reference digest in {SUMS.name}")
        elif ref[n] == digests[n]:
            say("PASS", f"{n}: SHA-256 matches reference")
        else:
            say("FAIL", f"{n}: SHA-256 {digests[n][:16]}... differs from reference {ref[n][:16]}...")


def main():
    ap = argparse.ArgumentParser(description="Fetch and verify the Elliptic Data Set")
    ap.add_argument("--from", dest="src", help="directory that already holds the three Elliptic CSV files")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink when using --from")
    ap.add_argument("--write-sums", action="store_true", help="write reference/elliptic.sha256 after verification")
    args = ap.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    if args.src:
        link_from(args.src, args.copy)
    for name in FILES:
        if (DEST / name).is_file():
            say("INFO", f"{name} present ({(DEST / name).stat().st_size / 1e6:,.1f} MB)")
        else:
            try:
                download(name)
            except Exception as exc:  # noqa: BLE001
                say("FAIL", f"could not obtain {name}: {exc}. Download the data set manually and rerun with --from DIR")
    if FAILS:
        sys.exit(1)

    check_structure()
    if FAILS:
        sys.exit(1)
    check_sums(args.write_sums)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
