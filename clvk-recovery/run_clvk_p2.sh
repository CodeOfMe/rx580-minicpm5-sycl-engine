#!/usr/bin/env bash
cd /home/hadoop/rx580-sycl
export SHIM_UNBUF_STDOUT=1 MAXNEW=2 TOKENS="248045,8678" STRATA_SH_STREAM=0 STRATA_HC_Q8=1 STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 STRATA_REVAL_EVERY=40
export STRATA_LOGITS_DUMP=/tmp/opencode/logits_clvk_p2.bin
export STRATA_DUMP_FIRST_LOGITS=/tmp/opencode/first_logits_clvk_p2.bin
export STRATA_DUMP_WINDOW_TOP2=/tmp/opencode/top2_clvk_p2.txt
export SHIM_MIRROR_VRAM_MIB=0
export EXPERT_CACHE=7800
export CLVK_CMD_BATCH_FLUSH=48
export CLVK_HOST_UNCACHED_MB=128
# Q6_K decode: non-planar head + wide RPW=4 kernel (bitwise golden; 48/48 verified)
export STRATA_Q6_PLANAR=0
export STRATA_MMVQ_WIDE=1
export STRATA_MMVQ_WIDE_RPW=4
export STRATA_MMVQ_A2=1
export STRATA_PLE_PROBE=1
export CLVK_CACHE_DIR=/home/hadoop/RX580/cache/clvk-pipeline-cache
export CLVK_DENORM_SUPPORT_MASKED=32 CLVK_CLSPV_LIBRARY_BUILTINS='log,log2,log10,exp2'
export LD_PRELOAD=/home/hadoop/rx580-sycl/usm-shim/shim.so
export OCL_ICD_VENDORS=/home/hadoop/RX580/persist/icd VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export SYCL_CACHE_DIR=/home/hadoop/RX580/cache/sycl-cache-clvk CLVK_SPIRV_ARCH=spir64 CLVK_PHYSICAL_ADDRESSING=1
export CLVK_CLSPV_PATH=/home/hadoop/RX580/persist/clvk-build24b/clspv CLVK_LLVMSPIRV_BIN=/home/hadoop/RX580/persist/clvk-build24b/llvm-spirv
export CLVK_CLSPV_OPTIONS='-cl-std=CL3.0 -inline-entry-points -hack-convert-to-float'
rm -f /tmp/opencode/logits_clvk_p2.bin /tmp/opencode/first_logits_clvk_p2.bin /tmp/opencode/top2_clvk_p2.txt
ulimit -c 0
source /home/hadoop/rx580-sycl/clvk-recovery/cpu_boost.sh
trap 'stop_cpu_boost' EXIT
trap 'stop_cpu_boost; exit 130' INT TERM
start_cpu_boost
timeout 900 bash run-test.sh --kv q4_0 --prefill-borrow --pcie-frac 0.55 > /home/hadoop/RX580/cache/clvk-p2.log 2>&1
echo "RC=$?" >> /home/hadoop/RX580/cache/clvk-p2.log
