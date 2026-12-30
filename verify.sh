#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python runs explicitly with literal exit 2
if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ "${PYTHONOPTIMIZE:-}" != "" ]; then
  echo "ERROR: refusing PYTHONOPTIMIZE=${PYTHONOPTIMIZE}" >&2
  exit 2
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

TMP_OUT="$(mktemp -d)"
trap 'rm -rf "$TMP_OUT"' EXIT

echo "=== 1. Check PYC_COUNT == 0 and no forbidden binaries/PDFs ==="
PYC_COUNT="$(find "$REPO_DIR" -path "$REPO_DIR/.git" -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l | tr -d ' ')"
echo "PYC_COUNT=$PYC_COUNT"
if [ "$PYC_COUNT" != "0" ]; then
  echo "ERROR: nonzero PYC_COUNT=$PYC_COUNT" >&2
  exit 1
fi
BAD_ASSETS="$(find "$REPO_DIR" -path "$REPO_DIR/.git" -prune -o \( -name '*.pdf' -o -name '*.tex' -o -name '*.fe' \) -print | wc -l | tr -d ' ')"
if [ "$BAD_ASSETS" != "0" ]; then
  echo "ERROR: forbidden redistributed asset count=$BAD_ASSETS" >&2
  exit 1
fi

echo "=== 2. Verify SHA-256 manifest ==="
python3 -B scripts/verify_manifest.py verify "$REPO_DIR"

echo "=== 3. Compile zero-warning ISO C++17 binaries ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMP_OUT/cross_check" src/cross_check.cpp
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMP_OUT/foam_solver" src/foam_solver.cpp
echo "CPP17_BUILD=OK (zero warnings)"

echo "=== 4. Recompute Theorems 1-3, WP-A15, Audit, and C++17 cross-check byte-identically ==="
python3 -B scripts/prove_theorem_1.py "$TMP_OUT/results_t1.json"
python3 -B scripts/prove_theorem_2.py "$TMP_OUT/results_t2.json"
python3 -B scripts/prove_theorem_3.py "$TMP_OUT/results_t3.json"
python3 -B scripts/check_wp_a15.py "$TMP_OUT/wp_a15_benchmark.json"
python3 -B scripts/audit_literature.py data/source_digest.json "$TMP_OUT/audit_report.json"
"$TMP_OUT/cross_check" > "$TMP_OUT/cpp_crosscheck.json"
python3 -B scripts/verify_cross.py "$TMP_OUT"

for f in results_t1.json results_t2.json results_t3.json wp_a15_benchmark.json audit_report.json cpp_crosscheck.json; do
  diff -u "data/$f" "$TMP_OUT/$f"
done
echo "DETERMINISM_T1_T3_AUDIT=BYTE_IDENTICAL"

echo "=== 5. Recompute Theorem 4 orbit classification & foam-run aggregation ==="
python3 -B scripts/prove_theorem_4.py data/foam_runs "$TMP_OUT/results_t4.json"
diff -u data/results_t4.json "$TMP_OUT/results_t4.json"
echo "DETERMINISM_T4=BYTE_IDENTICAL"

echo "=== 6. Spot-verify exact gradient check & L0 solve on C++17 foam_solver ==="
"$TMP_OUT/foam_solver" --mesh data/meshes/fcc2_williams.mesh --refine 0 --iters 1 --check-grad --quiet
"$TMP_OUT/foam_solver" --mesh data/meshes/hcp2_01.mesh --refine 0 --iters 1 --check-grad --quiet
"$TMP_OUT/foam_solver" --mesh data/meshes/bcc_kelvin.mesh --refine 0 --iters 1 --check-grad --quiet
"$TMP_OUT/foam_solver" --mesh data/meshes/fcc2_williams.mesh --refine 0 --iters 600 --tol 1e-9 --quiet --json "$TMP_OUT/smoke.json"
python3 -B -c "
import json
d = json.load(open('$TMP_OUT/smoke.json'))
assert d['area_raw'] < 12.0 * (2.0**0.5), f'L0 did not beat RD: {d[\"area_raw\"]}'
print('FOAM_SOLVER_SMOKE=OK', 'L0_area_raw=', f'{d[\"area_raw\"]:.10f}')
"

echo "=== 7. Markdown hygiene & leak checks ==="
python3 -B scripts/check_md.py "$REPO_DIR"
LEAK_HITS="$( (grep -rnE 'answer_keys/|OpenPhysics-Bench|/pscratch/sd/x/xhuang6|/global/homes/x/xhuang6|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}' "$REPO_DIR" --exclude-dir=.git --exclude='check_md.py' --exclude='tamper_tests.py' --exclude='verify.sh' || true) | wc -l | tr -d ' ')"
echo "LEAK_HITS=$LEAK_HITS"
if [ "$LEAK_HITS" != "0" ]; then
  echo "ERROR: LEAK_HITS=$LEAK_HITS" >&2
  exit 1
fi

echo "=== 8. Adversarial tamper test suite ==="
python3 -B scripts/tamper_tests.py "$REPO_DIR"

echo "=== 9. Final PYC_COUNT check ==="
PYC_END="$(find "$REPO_DIR" -path "$REPO_DIR/.git" -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l | tr -d ' ')"
echo "PYC_COUNT_END=$PYC_END"
if [ "$PYC_END" != "0" ]; then
  exit 1
fi

echo "VERIFY_ALL=PASS"
