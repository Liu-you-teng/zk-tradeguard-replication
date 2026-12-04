#!/usr/bin/env python3
"""Check the software environment against the reference machine and record it.

A missing required component is [FAIL]. A version that differs from the reference machine is
[WARN]: results are expected to stay within the tolerances in reference/expected_results.json,
but bit-level identity is not guaranteed across library versions.

Writes outputs/env/environment.json, which run_all.sh copies into the run manifest.
"""
import argparse
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = json.loads((ROOT / "reference" / "environment_reference.json").read_text(encoding="utf-8"))
FAILS = []


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)
    if tag == "FAIL":
        FAILS.append(msg)


def cmd_version(cmd, pattern):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return None
    m = re.search(pattern, out)
    return m.group(1) if m else out.strip()[:40]


def compare(name, have, ref, required):
    if have is None:
        say("FAIL" if required else "WARN", f"{name}: not found" + ("" if required else " (optional)"))
    elif ref is None:
        say("INFO", f"{name} {have}")
    elif have == ref or have.split("+")[0] == ref.split("+")[0]:
        say("PASS", f"{name} {have}")
    elif have.split(".")[:2] == ref.split(".")[:2]:
        say("PASS", f"{name} {have} (reference {ref}, same minor version)")
    else:
        say("WARN", f"{name} {have} (reference {ref}); results may differ within the stated tolerances")


def hardware():
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        mem = float("nan")
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), ram_gb=round(mem, 1), os=f"{platform.system()} {platform.release()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="exp1,exp2,exp4,exp5")
    args = ap.parse_args()
    exps = set(args.experiments.split(","))
    need_py = bool(exps & {"exp1", "exp4", "exp5"})
    need_node = bool(exps & {"exp2", "exp4", "exp5"})
    env = dict(hardware=hardware(), python={}, node={}, tools={})

    hw = env["hardware"]
    say("INFO", f"host: {hw['cpu']}, {hw['logical_cpus']} logical CPUs, {hw['ram_gb']} GB RAM, {hw['os']}")
    say("INFO", f"reference machine: {REF['hardware']}")
    if hw["ram_gb"] == hw["ram_gb"] and hw["ram_gb"] < 16:
        say("WARN", f"{hw['ram_gb']} GB RAM; exp1 on the full Elliptic graph was run with 30 GB")

    pyv = platform.python_version()
    env["python"]["python"] = pyv
    if sys.version_info < (3, 10):
        say("FAIL", f"python {pyv}; 3.10 or newer is required")
    else:
        compare("python", pyv, REF["python"].get("python"), True)

    if need_py:
        for mod, dist in REF["python_modules"].items():
            try:
                m = importlib.import_module(mod)
                ver = getattr(m, "__version__", "unknown")
            except Exception:  # noqa: BLE001
                ver = None
            env["python"][dist] = ver
            compare(dist, ver, REF["python"].get(dist), dist in REF["python_required"])

    if need_node:
        nv = cmd_version(["node", "--version"], r"v?(\d+\.\d+\.\d+)")
        env["node"]["node"] = nv
        compare("node", nv, REF["node"].get("node"), True)
        if nv and int(nv.split(".")[0]) < 18:
            say("FAIL", f"node {nv}; 18 or newer is required")
        env["node"]["npm"] = cmd_version(["npm", "--version"], r"(\d+\.\d+\.\d+)")
        compare("npm", env["node"]["npm"], None, True)
    if exps & {"exp2", "exp4", "exp5"}:
        cv = cmd_version(["circom", "--version"], r"(\d+\.\d+\.\d+)")
        env["tools"]["circom"] = cv
        compare("circom", cv, REF["tools"].get("circom"), "exp2" in exps)

    out = ROOT / "outputs" / "env"
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    if FAILS:
        say("FAIL", f"{len(FAILS)} required component(s) missing; see env/requirements.txt and README section 3")
        sys.exit(1)
    say("PASS", "environment check complete")


if __name__ == "__main__":
    main()
