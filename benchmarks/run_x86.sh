#!/usr/bin/env bash
# One command for an x86 Linux host, after `uv sync`:
#
#     benchmarks/run_x86.sh [--quick]
#
# Runs the engine-vs-C benchmark (default length about 5 minutes; --quick about 1), the same
# with xsimd switched off for the batched user term, and the vmath microbenchmark, and writes
# everything to benchmarks/results/<host>-<date>.md, which can be pasted back. Run it on a
# quiet machine, with nothing else timed at the same time.
set -euo pipefail
cd "$(dirname "$0")/.."

quick=""
[ "${1:-}" = "--quick" ] && quick="--quick"
mkdir -p benchmarks/results
out="benchmarks/results/$(hostname -s)-$(date +%Y-%m-%d).md"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

section() { printf '\n## %s\n\n```\n' "$1"; }
close() { printf '```\n'; }

{
    echo "# pigs benchmark: $(hostname -s), $(date -Iseconds)"
    section "Build"
    uv run python -c "import pigs._core as c; print(c.build_info())"
    git rev-parse --short HEAD 2>/dev/null || true
    close

    section "CPU"
    lscpu | grep -E 'Model name|Architecture|^CPU\(s\)|Thread|Core|MHz|L2|L3' || true
    echo "flags:" "$(grep -m1 -o -w -E 'avx2|fma|avx512f|avx512dq|avx512vl' /proc/cpuinfo | sort -u | tr '\n' ' ')"
    echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
    close

    section "Engine vs C (ns per attempt; ratio to the hand-written C move)"
    uv run python benchmarks/engine_vs_c/driver.py $quick
    close

    section "xsimd off (PIGS_CXXFLAGS=-DPIGS_NO_SIMD): batched user term, Gaussian and LJ"
    PIGS_CXXFLAGS=-DPIGS_NO_SIMD uv run python benchmarks/engine_vs_c/driver.py $quick --variants b
    close

    section "vmath (xsimd batches) against libm"
    xsimd="$(uv run python -c "import pigs._core as c; print(c.build_info()['xsimd_include'])")"
    inc="$(uv run python -c "import pigs._cxx as c; print(c.INCLUDE_DIR)")"
    c++ -std=c++20 -O3 -march=native -Wno-psabi -I"$inc" -I"$xsimd" \
        benchmarks/engine_vs_c/vmath_bench.cpp -o "$tmp/vmath_bench"
    "$tmp/vmath_bench"
    close
} 2>&1 | tee "$out"

echo
echo "written to $out"
