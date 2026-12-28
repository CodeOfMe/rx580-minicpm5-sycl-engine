#!/usr/bin/env bash
# build_sycl.sh - build the standalone MiniCPM5 RX 580 (SYCL/OpenCL via clvk-rusticl) runner.
#
# Mirrors build_p4.sh: the host-side code is reused unchanged (m5_gguf.cpp GGUF reader,
# m5_compute.cpp the validated fp32 CPU oracle that doubles as the correctness reference); only
# the device path is new - m5_sycl.cpp holds the SYCL kernels + GpuRunner, and m5_sycl_main.cpp
# is the CLI. The RX 580 (Polaris/gfx803) runs device code through
# dpclang -> SPIR-V -> clvk/rusticl -> RADV -> Vulkan; see /home/hadoop/rx580-sycl/PORT-NOTES.md.
#
# Three hard-won constraints (from the de-risk probes m5-sycl/risk_*.cpp and the load test):
#   1. ONE dpclang invocation, source mode, with -fsycl. Compiling host objects with g++/dpclang
#      separately and linking them fails: dpclang's object-file link does not attach libstdc++
#      (undefined std::__cxx11::basic_string / sized operator delete). Source mode links cleanly.
#   2. Every queue is in-order (sycl::property::queue::in_order) - the RX 580 hangs forever on
#      out-of-order completion.
#   3. -ffp-model=precise keeps device and host FP identical, so a kernel can be checked bitwise
#      against the CPU oracle.
# All sources are C++20 for the single invocation; m5_gguf/m5_compute are plain C++ and compile
# unchanged under it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
M5SRC="$HERE/../Strata-main/engine/src/minicpm5"   # reused P4 host code, in place
DPCPP=/usr/bin/dpclang
OUT=${1:-"$HERE/m5_sycl"}
SRCS=("$M5SRC/m5_gguf.cpp" "$M5SRC/m5_compute.cpp" "$HERE/m5_sycl.cpp" "$HERE/m5_sycl_main.cpp")
# The load-test build (no kernels/step yet) omits m5_compute.cpp and uses a minimal main.
if [[ "${1:-}" == "--loadtest" ]]; then
    SRCS=("$M5SRC/m5_gguf.cpp" "$HERE/m5_sycl.cpp" "/tmp/lt_main.cpp")
    OUT=/tmp/loadtest
    shift
fi
exec "$DPCPP" -O3 -std=c++20 -fsycl -fsycl-device-code-split=per_kernel -ffp-model=precise \
     -I"$HERE" -I"$M5SRC" "${SRCS[@]}" -o "$OUT"