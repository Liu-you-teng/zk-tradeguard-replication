#!/usr/bin/env python3
"""Write outputs/run_manifest.json: what was run, where, with which versions, and the SHA-256 of every output."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return r.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--experiments", required=True)
    ap.add_argument("--started", required=True)
    ap.add_argument("--finished", required=True)
    ap.add_argument("--steps", required=True, help="tab-separated file: step, status, seconds, log")
    args = ap.parse_args()

    steps = []
    for line in Path(args.steps).read_text(encoding="utf-8").splitlines():
        name, status, secs, log = line.split("\t")
        steps.append(dict(step=name, status=status, seconds=float(secs), log=log))
    env_file = OUT / "env" / "environment.json"
    ver_file = OUT / "verification_report.json"
    files = sorted(p for d in ("tables", "figures") for p in (OUT / d).rglob("*") if p.is_file())
    manifest = dict(
        package="ZK-TradeGuard replication package",
        package_version=json.loads((ROOT / "reference" / "expected_results.json").read_text(encoding="utf-8"))["version"],
        git_commit=git_commit(),
        profile=args.profile,
        experiments=args.experiments.split(","),
        started_utc=args.started,
        finished_utc=args.finished,
        steps=steps,
        environment=json.loads(env_file.read_text(encoding="utf-8")) if env_file.exists() else None,
        verification=json.loads(ver_file.read_text(encoding="utf-8"))["counts"] if ver_file.exists() else None,
        seeds=dict(exp1_models=[42, 43, 44, 45, 46], exp1_synthetic_graph=20261113, exp1_credit=20261114,
                   exp4_bootstrap=20261202, exp5_sample=20261203, exp5_oracle_models=42),
        outputs={str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in files},
    )
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[INFO] wrote outputs/run_manifest.json ({len(files)} output files hashed)")


if __name__ == "__main__":
    main()
