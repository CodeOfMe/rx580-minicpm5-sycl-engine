# RX580 MiniCPM5 SYCL Engine — Release Notes (2026-12-28)

This repository contains the consolidated RX580 porting workspace, optimized MiniCPM5-15B-A2.5B
SYCL engine, clvk/clspv toolchain patches/sources, usm shim and Strata engine source.

## Engine status

- Verified MiniCPM5-15B-A2.5B Q4_K_M on AMD Radeon RX 580 2048SP (RADV POLARIS10) via clvk/SPIR-V.
- Correctness gates: P1 48/48 and P2 48/48 identical to CPU oracle; smoke anchor `[33,354]`.
- Decode measured ~28.3–29.8 tok/s (latest 28.7/28.75; best observed 29.31/29.77) with bitwise
  `-ffp-model=precise`, in-order SYCL queue, `CLVK_ASYNC_SUBMIT=0`.
- Key optimizations: paired-column Q4/Q6 kernels, 64-bit contiguous input loads, predecoded Q4 192B
  blocks (float ds/mm), repacked Q6 276B blocks (int8 q lane layout), native cl_khr_fp16 conversion,
  magic-bit small-int-to-float conversion, device argmax, down MoE lane-accumulated combine.
- RX580 performance service sets `power_dpm_force_performance_level=high` (mclk 1500MHz); decode is
  currently GPU instruction/latency bound, not memory-bandwidth bound. 50 tok/s has not been reached.

## Important files

- `m5-sycl/m5_sycl.cpp`, `m5-sycl/m5_sycl` — verified optimized engine source & binary.
- `m5-sycl/OPTIMIZATION-PLAN.md` — full optimization history and handoff notes.
- `m5-sycl/run_p1p2.sh` — correctness gate script.
- `engine/` — built runtime binaries (`m5_sycl`, `libOpenCL.so.0.1`, `clspv`, `llvm-spirv`, `shim.so`).
- `persist/` — clvk/clspv source trees + upstream archives + patches used to build the runtime.
- `clvk-recovery/` — preserved clvk/clspv patches and recovery scripts.
- `usm-shim/` — USM emulation shim source and binary.
- `Strata-main/` — Strata engine source (build-sycl artifacts excluded).
- `scripts/` — runtime env setup, rebuild scripts and probe sources.
- `golden/` — P1/P2 oracle anchor files.

## Model weights

Model weights (~8.5 GiB) are not included in this repository/archive due GitHub/email size limits.
Download `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` from ModelScope `OpenBMB/MiniCPM5-15B-A2.5B-GGUF` into
`models/`; expected sha256 `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`.

## Rebuild / run

See `README.md`, `MANIFEST.md`, `scripts/rebuild_clvk_from_scratch.sh`,
`scripts/setup_custom_libclc.sh`, and `m5-sycl/build_sycl.sh`.
