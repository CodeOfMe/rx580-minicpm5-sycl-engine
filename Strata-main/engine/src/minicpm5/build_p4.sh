#!/usr/bin/env bash
# build_p4.sh - build the standalone MiniCPM5 Tesla P4 (CUDA sm_61) runner.
# Host files use g++-14 (CUDA 12.8 rejects gcc-15); the .cu goes through nvcc.
set -euo pipefail
cd "$(dirname "$0")"
NVCC=/usr/local/cuda-12.8/bin/nvcc
CXX=/usr/bin/g++-14
OUT=${1:-/tmp/opencode/mcp5_golden/m5_p4}
$CXX -O2 -std=c++17 -c m5_gguf.cpp -o /tmp/opencode/mcp5_golden/m5_gguf.o
$CXX -O2 -std=c++17 -c m5_compute.cpp -o /tmp/opencode/mcp5_golden/m5_compute.o
$CXX -O2 -std=c++17 -c m5_p4_main.cpp -o /tmp/opencode/mcp5_golden/m5_p4_main.o
$NVCC -O2 -Xcompiler -fopenmp -std=c++17 -arch=sm_61 -Wno-deprecated-gpu-targets -ccbin "$CXX" -c m5_cuda.cu -o /tmp/opencode/mcp5_golden/m5_cuda.o
$NVCC -arch=sm_61 -Xcompiler -fopenmp -ccbin "$CXX" /tmp/opencode/mcp5_golden/m5_gguf.o /tmp/opencode/mcp5_golden/m5_compute.o /tmp/opencode/mcp5_golden/m5_p4_main.o /tmp/opencode/mcp5_golden/m5_cuda.o -o "$OUT"
echo "built $OUT"
