#!/usr/bin/env bash
# Reproduce every figure in results/. Add --quick for a fast smoke run.
set -euo pipefail
cd "$(dirname "$0")"
for s in e1_validation e2_conserved_quantity e3_extinction_vs_N e4_mechanism_controls e5_dense_steric; do
  echo "== $s"
  python3 -W ignore "$s.py" "$@"
done
