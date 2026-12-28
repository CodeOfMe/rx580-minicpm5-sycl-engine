#!/usr/bin/env bash
# Source this file to use the persistent RX580 SYCL/clvk runtime.
# All paths live under /home/hadoop/RX580 and survive reboot.
export RX580_ROOT=/home/hadoop/RX580
export RX580_PERSIST=$RX580_ROOT/persist
export LD_PRELOAD=$RX580_ROOT/usm-shim/shim.so
export OCL_ICD_VENDORS=$RX580_PERSIST/icd
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export SYCL_CACHE_DIR=$RX580_ROOT/cache/sycl-cache-clvk
export CLVK_SPIRV_ARCH=spir64
export CLVK_PHYSICAL_ADDRESSING=1
export CLVK_ASYNC_SUBMIT=0
export CLVK_CACHE_DIR=$RX580_ROOT/cache/clvk-pipeline-cache
export CLVK_CLSPV_PATH=$RX580_PERSIST/clvk-build24b/clspv
export CLVK_LLVMSPIRV_BIN=$RX580_PERSIST/clvk-build24b/llvm-spirv
export CLVK_CLSPV_OPTIONS='-cl-std=CL3.0 -inline-entry-points -hack-convert-to-float'
export ONEAPI_DEVICE_SELECTOR=opencl:gpu
# Verified MiniCPM5 RX580 runner stack (2026-12-25, P1/P2 48/48, ~14 tok/s)
export M5_PERM_X=1
export M5_ROPE_IN_ATTN=1
export M5_SEP_SILU=1
export M5_ATTN128=1
export M5_SKIP_KERNEL_WAITS=1
export M5_ROUTER_GRID=1
export M5_WAVE64=1
export M5_WAVE64_Q6=1
export M5_WAVE64_GU=1
export M5_WAVE64_GU_SINGLE=1
export M5_WAVE64_DOWN=1
export M5_WAVE64_RMS=1
export M5_WAVE64_ROUTER=1
export M5_WAVE64_SMALL=1
export M5_RMS_GROUP=256
export M5_DEVICE_SILU=1
export M5_DEVICE_GATE=1
export M5_DEVICE_RMS=1
export M5_FUSED_PROJ=1
export M5_FUSED_ROPEKV=1
export M5_FUSED_ATTN=1
export M5_FUSED_COMBINE=1
export M5_FUSED_GU_SHARED=1
export M5_FUSED_DOWN_ALL=1
