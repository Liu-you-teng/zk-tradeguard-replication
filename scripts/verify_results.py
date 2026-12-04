#!/usr/bin/env python3
"""Compare reproduced outputs with the reported reference values.

Each check in reference/expected_results.json names a source value (a CSV cell or a JSON path),
a rule, and the reference value. Rules:
  exact        observed == ref
  abs          |observed - ref| <= tol
  rel          |observed - ref| <= tol * |ref|
  true         observed is True
  gt / lt      observed > bound / observed < bound
  compare      observed (left) <op> observed (right); used for qualitative claims such as
               "model A outranks model B", which should hold even when levels shift
  info         hardware-dependent quantity; reported with its ratio to the reference, not graded

Exit status is 1 if any graded check fails.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "reference" / "expected_results.json"
_cache = {}


def load(rel):
    if rel not in _cache:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        if p.suffix == ".csv":
            with open(p, encoding="utf-8-sig", newline="") as fh:
                _cache[rel] = list(csv.DictReader(fh))
        else:
            _cache[rel] = json.loads(p.read_text(encoding="utf-8"))
    return _cache[rel]


def walk(obj, path):
    for part in path.split(".") if path else []:
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def aggregate(v, agg):
    if not agg:
        return v
    name, _, arg = agg.partition(":")
    if name == "len":
        return len(v)
    if name == "count_true":
        return sum(1 for x in v if x.get(arg) is True)
    if name == "all_true":
        return all(x.get(arg) is True for x in v)
    if name == "all_startswith":
        return all(str(x).startswith(arg) for x in v)
    if name == "max":
        return max(x[arg] for x in v)
    raise ValueError(f"unknown aggregate {agg}")


def value(src):
    data = load(src["file"])
    if isinstance(data, list) and "row" in src:
        rows = [r for r in data if all(r.get(k) == v for k, v in src["row"].items())]
        if len(rows) != 1:
            raise KeyError(f"{len(rows)} rows match {src['row']} in {src['file']}")
        raw = rows[0][src["field"]]
        try:
            return float(raw)
        except ValueError:
            return raw
    return aggregate(walk(data, src.get("path", "")), src.get("agg"))


def fmt(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return str(x)
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) >= 100):
        return f"{x:,.0f}"
    return f"{x:.4f}"


def run_check(c):
    rule = c["rule"]
    obs = value(c["source"])
    if rule == "compare":
        right = value(c["right"])
        ok = {">": obs > right, ">=": obs >= right, "<": obs < right}[c["op"]]
        return ok, f"{fmt(obs)} {c['op']} {fmt(right)}"
    if rule == "info":
        ratio = obs / c["ref"] if c["ref"] else float("nan")
        f1 = lambda x: f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"
        return None, f"observed {f1(obs)} {c.get('unit', '')}, reference {f1(c['ref'])} (ratio {ratio:.2f}; hardware dependent, not graded)"
    if rule == "exact":
        return obs == c["ref"], f"observed {fmt(obs)}, reference {fmt(c['ref'])}, exact"
    if rule == "true":
        return obs is True, f"observed {fmt(obs)}"
    if rule in ("gt", "lt"):
        ok = obs > c["bound"] if rule == "gt" else obs < c["bound"]
        return ok, f"observed {fmt(obs)}, required {'>' if rule == 'gt' else '<'} {fmt(c['bound'])}"
    if rule in ("abs", "rel"):
        tol = c["tol"] if rule == "abs" else c["tol"] * abs(c["ref"])
        ok = isinstance(obs, (int, float)) and not math.isnan(obs) and abs(obs - c["ref"]) <= tol + 1e-12
        tol_txt = f"+/-{fmt(c['tol'])}" if rule == "abs" else f"+/-{c['tol']:.1%}"
        return ok, f"observed {fmt(obs)}, reference {fmt(c['ref'])}, tolerance {tol_txt}"
    raise ValueError(f"unknown rule {rule}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["full", "quick"], default="full")
    ap.add_argument("--experiments", default="exp1,exp2,exp4,exp5")
    args = ap.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    exps = set(args.experiments.split(","))

    counts = dict(PASS=0, FAIL=0, INFO=0, SKIP=0)
    report = []
    for c in spec["checks"]:
        if c["experiment"] not in exps:
            continue
        if args.profile not in c.get("profiles", ["full"]):
            counts["SKIP"] += 1
            continue
        try:
            ok, detail = run_check(c)
        except FileNotFoundError as exc:
            ok, detail = False, f"output file missing: {exc}"
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            ok, detail = False, f"value not found: {exc}"
        tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        counts[tag] += 1
        print(f"[{tag}] {c['id']:<52} {detail}", flush=True)
        report.append(dict(id=c["id"], experiment=c["experiment"], status=tag, detail=detail, description=c.get("desc", "")))

    out = ROOT / "outputs" / "verification_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(profile=args.profile, experiments=sorted(exps), counts=counts,
                                   checked_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), checks=report),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    summary = f"{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['INFO']} INFO (not graded)"
    if counts["SKIP"]:
        summary += f", {counts['SKIP']} not applicable to the {args.profile} profile"
    print(f"[{'FAIL' if counts['FAIL'] else 'PASS'}] verification: {summary}", flush=True)
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
