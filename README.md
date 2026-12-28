# RX580 persistent porting/recovery workspace

Created 2026-12-27. All RX580 SYCL/OpenCL/clvk assets that previously lived in
`/home/hadoop/rx580-sycl` or the volatile `/tmp/opencode` tmpfs now live here
(or in this tree's `persist/` / `cache/` / `models/` / `golden/` dirs).
The compatibility symlink `/home/hadoop/rx580-sycl -> /home/hadoop/RX580` is kept.

## Layout

- `m5-sycl/` — MiniCPM5-15B-A2.5B SYCL runner sources, verified binary
  (`m5_sycl`), `build_sycl.sh`, `run_p1p2.sh`, optimization history
  (`OPTIMIZATION-PLAN.md`), backups. Verified source sha256:
  `b7c1585dbcb6fa00048cba496f91a3461c3aa259277cfaa1f98e178ea002f047` (2026-12-27 pair-column optimization; was `81079b8b...` before).
- `Strata-main/` — Strata engine source and MiniCPM5 CPU/CUDA/SYCL port work.
- `usm-shim/` — USM emulation LD_PRELOAD shim (`shim.so`, `shim.cpp`, backups).
- `clvk-recovery/` — replayed clvk/clspv patches, logs, recovery scripts,
  `SESSION_STATE.md` (historical `/tmp/opencode` paths are from the rebuild
  session; current persistent paths are below).
- `persist/` — persistent rebuilt runtime:
  - `archives/` — upstream source tarballs (clvk, clspv, OpenCL/SPIRV headers,
    SPIRV-LLVM-Translator, SPIRV-Tools).
  - `clvk-src/` — clvk @ `4e82a062...` + `clvk_all_fast_v5.patch` + `supports_fp64()`
    patch (`device.hpp` returns `m_features.features.shaderFloat64`).
    Includes `CLVK_SMALL_GTT_MB` device-memory hook.
  - `clspv-src/` — clspv @ `a2f3e19...` + `clspv_all_fast_v2.patch`.
  - `clvk-build24b/` — built `libOpenCL.so.0.1`, `clspv`, `llvm-spirv`.
  - `icd/clvk.icd` — points at `persist/clvk-build24b/libOpenCL.so.0.1`.
  - `llvm24-layout/`, `llvm24-clang-layout/`, `empty-libclc/`, `libclc/` —
    LLVM 24 layout and embedded Mesa libclc (FMA) build inputs.
- `cache/` — `SYCL_CACHE_DIR` and `CLVK_CACHE_DIR` (safe to clear; will rebuild).
- `models/` — `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (sha256
  `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`,
  9,115,883,936 bytes).
- `golden/` — oracle-anchored `p1_m5.txt` / `p2_m5.txt` (48 GEN_IDS each) and
  `m5_oracle` binary built from `oracle_top5.cpp` + miniCPM5 CPU sources.
- `scripts/` — `rx580-env.sh` (source to configure runtime),
  `setup_custom_libclc.sh`, `rebuild_clvk_from_scratch.sh`.
- `deb-src/` — Mesa/spirv-tools source archives.

## Quick use (MiniCPM5 RX580 SYCL gate)

```bash
source /home/hadoop/RX580/scripts/rx580-env.sh
cd /home/hadoop/RX580/m5-sycl
./m5_sycl --model /home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --tokens '0,19301' --max-new 2 --time      # smoke must print GEN_IDS:33 / 354
./run_p1p2.sh                                # P1/P2 must each be 48/48 PASS
```

Do not use fast-math/FMA or remove `-ffp-model=precise`; the runner was
verified bitwise identical to the CPU oracle with an in-order SYCL queue and
`CLVK_ASYNC_SUBMIT=0` (set by `M5_SKIP_KERNEL_WAITS=1` / `rx580-env.sh`).

## Rebuild clvk from scratch

```bash
/home/hadoop/RX580/scripts/rebuild_clvk_from_scratch.sh
```

The script downloads upstream archives (via `gh-proxy.com` / `ghproxy.net`),
applies the preserved patches, patches `supports_fp64()`, builds
`llvm-spirv`/`clspv`, runs `setup_custom_libclc.sh`, builds `OpenCL`, and
refreshes `persist/icd/clvk.icd`.

## Model recovery

If the Q4 model is lost, re-download from ModelScope:

```bash
aria2c -x 8 -s 8 -c --auto-file-renaming=false \
  -d /home/hadoop/RX580/models -o MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  'https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/master/MiniCPM5-15B-A2.5B-Q4_K_M.gguf'
sha256sum /home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
# expected 658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523
```

Golden regeneration (CPU oracle; slow):

```bash
SRC=/home/hadoop/RX580/Strata-main/engine/src/minicpm5
g++ -O2 -std=c++17 -I"$SRC" -I/home/hadoop/RX580/m5-sycl \
  /home/hadoop/RX580/m5-sycl/oracle_top5.cpp "$SRC/m5_gguf.cpp" "$SRC/m5_compute.cpp" \
  -o /home/hadoop/RX580/golden/m5_oracle -lpthread
M=/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
/home/hadoop/RX580/golden/m5_oracle -m "$M" \
  --tokens '0,608,4894,304,6918,357,280,4321,2837,374,836,2890,33,5311,33,316,3499,35,7338,1338,7570' \
  -n 48 | grep '^GEN_IDS' > /home/hadoop/RX580/golden/p1_m5.txt
/home/hadoop/RX580/golden/m5_oracle -m "$M" --tokens '0,28898,5217,4759' \
  -n 48 | grep '^GEN_IDS' > /home/hadoop/RX580/golden/p2_m5.txt
```

## Notes

- `Models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf` remains
  the only old MiniCPM5 model; current `m5_sycl` does not support its packed
  Q3_K layout.
- P4 production (Spark-X2.6-4B via `/home/hadoop/minicpm5-test/zyt-llama-server.sh`)
  is separate and untouched by this workspace.
- RX580 runtime requires an **in-order** SYCL queue; an out-of-order queue can
  deadlock inside `libsycl.so` handler finalization with clvk.
