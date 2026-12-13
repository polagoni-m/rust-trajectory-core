#!/usr/bin/env bash
# Cross-builds everything for linux/aarch64 with Bazel, runs every test under
# qemu-aarch64-static, runs the CLI once, and records the transcript.
# Usage: scripts/qemu_aarch64_test.sh [output-file]
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/aarch64_qemu_test.txt}"
mkdir -p "$(dirname "$out")"
{
  echo "# aarch64 cross-build + QEMU user-mode test run"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -srm)"
  echo "bazel: $(bazel --version)"
  echo "qemu: $(qemu-aarch64-static --version | head -1)"
  echo "cross gcc: $(aarch64-linux-gnu-gcc --version | head -1)"
  echo
  echo "## bazel test --config=qemu_aarch64 //... (results not cached)"
  bazel test --config=qemu_aarch64 --nocache_test_results --test_summary=detailed \
    --curses=no --color=no //... 2>&1 | grep -vE '^(Loading|Analyzing|INFO: From|\[)' || true
  echo
  echo "## file types of the test binaries"
  bin="$(bazel info --config=aarch64 --compilation_mode=opt bazel-bin 2>/dev/null)"
  for t in crates/trajcore/unit_test crates/trajcore/properties_test crates/trajcore/golden_test \
           crates/trajcore-cli/trajcore crates/trajcore-cpp/live_parity_test cpp_reference/trajectory_test; do
    echo "$t: $(file -b "$bin/$t" | cut -d, -f1-2)"
  done
  echo
  echo "## Rust test binaries run directly under QEMU (per-test counts)"
  for t in crates/trajcore/unit_test crates/trajcore/properties_test crates/trajcore/golden_test \
           crates/trajcore-cli/unit_test crates/trajcore-cpp/unit_test crates/trajcore-cpp/live_parity_test; do
    echo "$t: $(qemu-aarch64-static -L /usr/aarch64-linux-gnu "$bin/$t" 2>&1 | grep 'test result')"
  done
  echo
  echo "## CLI under QEMU: trajcore plan -i testdata/waypoints/square.yaml --dt 1.0"
  qemu-aarch64-static -L /usr/aarch64-linux-gnu "$bin/crates/trajcore-cli/trajcore" \
    plan -i testdata/waypoints/square.yaml --dt 1.0 2>&1 | head -5
} | tee "$out"
