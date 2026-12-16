#!/usr/bin/env bash
# Regenerates results/vehicle_dynamics/: SymPy and SciPy vector checks, the
# trajcore-dyn test transcript, validation against the independent reference
# simulation, the LQR vs MPC comparison and the plots.
# Needs: Rust, python3 with tools/requirements.txt and matplotlib.
# Usage: scripts/vehicle_dyn_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/vehicle_dynamics
mkdir -p "$out"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
scrub() { sed -e "s|$PWD|.|g" -e "s|$HOME|~|g" -e "s|$tmp|<tmp>|g"; }

{
  echo "# python3 tools/eom_sympy.py --check"
  python3 tools/eom_sympy.py --check
  echo
  echo "# python3 tools/dare_vectors.py --check"
  python3 tools/dare_vectors.py --check
} 2>&1 | scrub | tee "$out/sympy_scipy_checks.txt"

{
  echo "# cargo test -p trajcore-dyn -- --nocapture  ($(cargo --version))"
  cargo test -p trajcore-dyn -- --nocapture 2>&1 | grep -vE '^\s+(Compiling|Finished|Running|Doc-tests)' \
    | grep -vE '^$'
} 2>&1 | scrub | tee "$out/cargo_test.txt"

cargo build --release -p trajcore-dyn
{
  echo "# vehicle_dyn validate + tools/reference_sim.py --check"
  target/release/vehicle_dyn validate "$tmp/validate"
  python3 tools/reference_sim.py "$tmp/validate" --out "$out" --check
} 2>&1 | scrub | tee "$out/validation_log.txt"

{
  echo "# vehicle_dyn compare (machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), shared with other jobs)"
  rm -rf "$out/traces"
  target/release/vehicle_dyn compare "$out"
} 2>&1 | scrub | tee "$out/compare_log.txt"

python3 tools/plot_vehicle.py "$out"
echo "wrote $out"
