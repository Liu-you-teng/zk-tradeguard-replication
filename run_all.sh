#!/usr/bin/env bash
# ZK-TradeGuard replication package: one command reproduces exp1, exp2, exp4 and exp5
# and checks the outputs against reference/expected_results.json.
#
#   ./run_all.sh                      full replication; per-step runtimes are written to outputs/run_manifest.json
#   ./run_all.sh --quick              smoke test: fewer seeds, runs and cases; structural checks only
#   ./run_all.sh --only exp2,exp5     subset (dependencies: exp4 needs exp1 and exp2; exp5 needs exp2)
#   ./run_all.sh --elliptic-dir DIR   use an existing local copy of the Elliptic CSV files
#   ./run_all.sh --verbose            stream every experiment log to the terminal
#   ./run_all.sh --record-reference   after a passing full run, record data checksums and the Python environment
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
PROFILE=full
ONLY="exp1,exp2,exp4,exp5"
ELLIPTIC_DIR=""
VERBOSE=0
RECORD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) PROFILE=quick ;;
    --only) ONLY="$2"; shift ;;
    --elliptic-dir) ELLIPTIC_DIR="$2"; shift ;;
    --verbose|-v) VERBOSE=1 ;;
    --record-reference) RECORD=1 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[FAIL] unknown option: $1"; exit 2 ;;
  esac
  shift
done

has() { [[ ",$ONLY," == *",$1,"* ]]; }
LOGS="$ROOT/logs"; mkdir -p "$LOGS" outputs/tables outputs/figures
STEPS="$LOGS/steps.tsv"; : > "$STEPS"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export PYTHONUNBUFFERED=1 HARDHAT_DISABLE_TELEMETRY_PROMPT=true

step() {   # step <name> <log file> <workdir> <command...>
  local name="$1" log="$2" dir="$3"; shift 3
  echo "[INFO] $name: started (log: logs/$(basename "$log"))"
  local t0=$SECONDS rc=0
  if [[ $VERBOSE -eq 1 ]]; then
    ( cd "$dir" && "$@" ) < /dev/null 2>&1 | tee "$log" || rc=${PIPESTATUS[0]}
  else
    ( cd "$dir" && "$@" ) < /dev/null > "$log" 2>&1 || rc=$?
  fi
  local dt=$((SECONDS - t0))
  if [[ $rc -eq 0 ]]; then
    printf '%s\tok\t%s\t%s\n' "$name" "$dt" "logs/$(basename "$log")" >> "$STEPS"
    echo "[PASS] $name: finished in ${dt} s"
  else
    printf '%s\tfailed\t%s\t%s\n' "$name" "$dt" "logs/$(basename "$log")" >> "$STEPS"
    echo "[FAIL] $name: exit code $rc after ${dt} s; last lines of logs/$(basename "$log"):"
    tail -n 15 "$log" | sed 's/^/       /'
    exit 1
  fi
}

npm_install() {   # npm_install <dir>
  if [[ -d "$1/node_modules" ]]; then
    echo "[INFO] $(basename "$1"): node_modules present, install skipped"
  elif [[ -f "$1/package-lock.json" ]]; then
    step "npm ci ($(basename "$1"))" "$LOGS/npm_$(basename "$1").log" "$1" npm ci --no-audit --no-fund
  else
    step "npm install ($(basename "$1"))" "$LOGS/npm_$(basename "$1").log" "$1" npm install --no-audit --no-fund
  fi
}

echo "[INFO] ZK-TradeGuard replication package, profile: $PROFILE, experiments: $ONLY"
echo "[INFO] started $STARTED"

# 1. environment
"$PY" scripts/check_env.py --experiments "$ONLY"

# 2. data (exp1, exp4 and exp5 read the Elliptic data set)
if has exp1 || has exp4 || has exp5; then
  FETCH=("$PY" scripts/fetch_elliptic.py)
  [[ -n "$ELLIPTIC_DIR" ]] && FETCH+=(--from "$ELLIPTIC_DIR")
  step "data: Elliptic fetch and verification" "$LOGS/data.log" "$ROOT" "${FETCH[@]}"
  grep -E '^\[(PASS|WARN|FAIL)\]' "$LOGS/data.log" | sed 's/^/       /' || true
fi

# 3. exp1: AI risk score R and trade credit score S
if has exp1; then
  A=(); [[ $PROFILE == quick ]] && A=(--quick)
  step "exp1: AI risk score R and credit score S" "$LOGS/exp1.log" "$ROOT/exp1_ai_aml" "$PY" run_exp1_ai.py ${A[@]+"${A[@]}"}
fi

# 4. exp2: Groth16 circuit, three-party phase-2 setup, proving benchmark, adversarial witnesses
if has exp2 || has exp4 || has exp5; then npm_install "$ROOT/exp2_groth16_circuit"; fi
if has exp2; then
  A=(); [[ $PROFILE == quick ]] && A=(--runs=5)
  step "exp2: Groth16 circuit benchmark" "$LOGS/exp2.log" "$ROOT/exp2_groth16_circuit" node run_exp2_benchmark.js ${A[@]+"${A[@]}"}
  grep -E '^\[(PASS|FAIL)\]' "$LOGS/exp2.log" | sed 's/^/       /' || true
fi

# 5. exp4: bootstrap confidence intervals (needs exp1 predictions) and proof throughput (needs exp2 build)
if has exp4; then
  if [[ $PROFILE == quick ]]; then
    echo "[INFO] exp4.1 bootstrap: not run in the quick profile (it requires the full exp1 run)"
  else
    step "exp4.1: bootstrap confidence intervals" "$LOGS/exp4_bootstrap.log" "$ROOT/exp4_robustness" "$PY" run_exp4_bootstrap.py
  fi
  A=(); [[ $PROFILE == quick ]] && A=(--levels=1,2 --per=2 --verify=20)
  step "exp4.2: proof throughput" "$LOGS/exp4_throughput.log" "$ROOT/exp2_groth16_circuit" node run_exp4_throughput.js ${A[@]+"${A[@]}"}
fi

# 6. exp5: AI oracle -> Groth16 proof -> settlement contract on a local EVM -> regulator decryption
if has exp5; then
  npm_install "$ROOT/exp5_integration"
  E=""; [[ $PROFILE == quick ]] && E="--n=24"
  step "exp5: end-to-end integration" "$LOGS/exp5.log" "$ROOT/exp5_integration" env E2E_ARGS="$E" npm run e2e
  grep -E '^\[(PASS|FAIL)\]' "$LOGS/exp5.log" | sed 's/^/       /' || true
fi

# 7. verification and manifest
echo "[INFO] verification against reference/expected_results.json"
VRC=0
"$PY" scripts/verify_results.py --profile "$PROFILE" --experiments "$ONLY" || VRC=$?
FINISHED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PY" scripts/write_manifest.py --profile "$PROFILE" --experiments "$ONLY" \
  --started "$STARTED" --finished "$FINISHED" --steps "$STEPS"

if [[ $RECORD -eq 1 ]]; then
  if [[ $PROFILE != full || $VRC -ne 0 ]]; then
    echo "[FAIL] --record-reference requires a full run with every graded check passing"; exit 1
  fi
  "$PY" scripts/fetch_elliptic.py --write-sums
  "$PY" -m pip freeze > reference/pip_freeze_reference.txt 2>/dev/null || true
  echo "[INFO] recorded reference/elliptic.sha256 and reference/pip_freeze_reference.txt; commit them with the package-lock.json files"
fi

echo "[INFO] outputs: outputs/tables, outputs/figures, outputs/verification_report.json, outputs/run_manifest.json"
if [[ $VRC -eq 0 ]]; then echo "[PASS] replication complete ($PROFILE profile)"; else echo "[FAIL] replication finished with failed checks; see outputs/verification_report.json"; fi
exit $VRC
