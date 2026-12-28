# RX580 manifest (2026-12-27)

Root: `/home/hadoop/RX580` (symlink `/home/hadoop/rx580-sycl` -> this root).

## Critical runtime

| Path | Notes |
|---|---|
| `persist/clvk-build24b/libOpenCL.so.0.1` | patched clvk OpenCL 3.0 ICD driver |
| `persist/clvk-build24b/clspv` | patched clspv compiler |
| `persist/clvk-build24b/llvm-spirv` | LLVM-SPIRV translator |
| `persist/icd/clvk.icd` | points to libOpenCL.so.0.1 |
| `persist/clvk-src/` | clvk source @4e82a062 + `clvk_all_fast_v5.patch` + fp64 fix |
| `persist/clspv-src/` | clspv source @a2f3e19 + `clspv_all_fast_v2.patch` |
| `usm-shim/shim.so` | USM emulation shim (matches `shim.cpp.golden-final4` history) |
| `m5-sycl/m5_sycl` | verified MiniCPM5 SYCL binary |
| `m5-sycl/m5_sycl.cpp` | sha256 `b7c1585dbcb6fa00048cba496f91a3461c3aa259277cfaa1f98e178ea002f047` (2026-12-27 pair-column optimization) |
| `models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | sha256 `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` (download/verify) |
| `golden/p1_m5.txt`, `golden/p2_m5.txt` | 48-token oracle anchors |
| `scripts/rx580-env.sh` | runtime environment exports |
| `scripts/rebuild_clvk_from_scratch.sh` | full clvk/clspv rebuild |
| `scripts/setup_custom_libclc.sh` | Mesa libclc + FMA embedded clspv library |

## Historical assets kept

- `clvk-recovery/`: patches, replay scripts, `SESSION_STATE.md`, round logs.
- `Strata-main/`: Strata engine source + MiniCPM5 CUDA/SYCL/CPU reference.
- `deb-src/`: Mesa / SPIRV-Tools source archives.
- `usm-shim/`: shim sources, backups, diagnostics.
- `/home/hadoop/Models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`:
  legacy Q3 LCO model; not supported by current `m5_sycl` Q4_K path.

## Verification performed 2026-12-27

- Rebuilt clvk/clspv persistently from preserved archives/patches under
  `persist/`; `clinfo` reports `clvk` on `AMD Radeon RX 580 2048SP
  (RADV POLARIS10)` with `cl_khr_fp64`.
- Direct OpenCL kernel execute/readback passed; SYCL USM+double test passed
  with in-order queue, `LD_PRELOAD=usm-shim/shim.so`, `CLVK_ASYNC_SUBMIT=0`.
- Known trap: out-of-order SYCL queue deadlocks in `libsycl.so` finalization
  with clvk; use `sycl::property::queue::in_order{}` (m5 runner does).
- Re-downloaded `models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (sha256
  `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` verified).
- Regenerated `golden/p1_m5.txt` / `golden/p2_m5.txt` from `golden/m5_oracle`.
- `m5-sycl/run_p1p2.sh` verified 2026-12-27 after pair-column optimization:
  P1 48/48 PASS (decode 28.27 tok/s), P2 48/48 PASS (decode 28.82 tok/s),
  smoke anchor `33,354`; P4 untouched.
