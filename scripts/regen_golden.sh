#!/usr/bin/env bash
# Regenerates testdata/golden/*.csv from the C++ reference (built by Bazel).
set -euo pipefail
cd "$(dirname "$0")/.."
bazel build //cpp_reference:golden_tool
tool="$(bazel cquery --output=files //cpp_reference:golden_tool 2>/dev/null)"
for case in testdata/golden/*.case; do
  "$tool" gen "$case" > "${case%.case}.csv"
  echo "wrote ${case%.case}.csv"
done
