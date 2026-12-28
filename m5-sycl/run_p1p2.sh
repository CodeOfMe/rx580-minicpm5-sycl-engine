#!/usr/bin/env bash
# run_p1p2.sh - run the P1/P2 oracle-anchored prompts on the RX 580 runner and diff the
# generated ids against the validated fp32 CPU oracle (the same 48/48 check the P4 runner
# passed). Timings go to the .err logs; the PASS/FAIL lines are the correctness gate.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
GOLDEN=/home/hadoop/RX580/golden
MODEL=${M5_MODEL:-/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf}
if [ ! -f "$MODEL" ]; then
    for cand in /home/hadoop/Models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
                /home/hadoop/Models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf; do
        if [ -f "$cand" ]; then MODEL=$cand; break; fi
    done
fi
P1="0,608,4894,304,6918,357,280,4321,2837,374,836,2890,33,5311,33,316,3499,35,7338,1338,7570"
P2="0,28898,5217,4759"

export LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so
export OCL_ICD_VENDORS=/home/hadoop/RX580/persist/icd
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export SYCL_CACHE_DIR=/home/hadoop/RX580/cache/sycl-cache-clvk
export CLVK_SPIRV_ARCH=spir64
export CLVK_PHYSICAL_ADDRESSING=1
export CLVK_CACHE_DIR=/home/hadoop/RX580/cache/clvk-pipeline-cache
export CLVK_CLSPV_PATH=/home/hadoop/RX580/persist/clvk-build24b/clspv
export CLVK_LLVMSPIRV_BIN=/home/hadoop/RX580/persist/clvk-build24b/llvm-spirv
export CLVK_CLSPV_OPTIONS='-cl-std=CL3.0 -inline-entry-points -hack-convert-to-float'
export ONEAPI_DEVICE_SELECTOR=opencl:gpu
# Verified MiniCPM5 RX580 runner stack (2026-12-25)
export M5_PERM_X=1 M5_ROPE_IN_ATTN=1 M5_SEP_SILU=1 M5_ATTN128=1
export M5_SKIP_KERNEL_WAITS=1 M5_ROUTER_GRID=1
export M5_WAVE64=1 M5_WAVE64_Q6=1 M5_WAVE64_GU=1 M5_WAVE64_GU_SINGLE=1
export M5_WAVE64_DOWN=1 M5_WAVE64_RMS=1 M5_WAVE64_ROUTER=1 M5_WAVE64_SMALL=1
export M5_RMS_GROUP=256 M5_DEVICE_SILU=1 M5_DEVICE_GATE=1 M5_DEVICE_RMS=1
export M5_FUSED_PROJ=1 M5_FUSED_ROPEKV=1 M5_FUSED_ATTN=1 M5_FUSED_COMBINE=1
export M5_FUSED_GU_SHARED=1 M5_FUSED_DOWN_ALL=1

overall=0

check() {  # check <name> <out> <golden>
    local name="$1" out="$2" golden="$3"
    grep GEN_IDS "$out" > "$out.gen" || true
    local n; n=$(wc -l < "$out.gen")
    if diff -q "$out.gen" "$golden" > /dev/null 2>&1; then
        echo "$name: PASS ($n/$n identical to oracle)"
    else
        echo "$name: FAIL ($n lines; first differences:)"
        diff "$out.gen" "$golden" | head -8
        overall=1
    fi
}

"$HERE/m5_sycl" --model "$MODEL" --tokens "$P1" --max-new 48 --time \
    > "$GOLDEN/rx580_p1.txt" 2> "$GOLDEN/rx580_p1.err"
rc=$?
echo "P1 exit: $rc"; tail -1 "$GOLDEN/rx580_p1.err"
[ "$rc" -eq 0 ] || overall=1
check P1 "$GOLDEN/rx580_p1.txt" "$GOLDEN/p1_m5.txt"

"$HERE/m5_sycl" --model "$MODEL" --tokens "$P2" --max-new 48 --time \
    > "$GOLDEN/rx580_p2.txt" 2> "$GOLDEN/rx580_p2.err"
rc=$?
echo "P2 exit: $rc"; tail -1 "$GOLDEN/rx580_p2.err"
[ "$rc" -eq 0 ] || overall=1
check P2 "$GOLDEN/rx580_p2.txt" "$GOLDEN/p2_m5.txt"

exit "$overall"