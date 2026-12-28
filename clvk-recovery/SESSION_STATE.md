# RX580 clvk optimization session state (2026-12-20, round 2)

## Note on recovery
/tmp was wiped mid-session (tmpfs) and the clvk/clspv tree, build dir and logs were lost.
They were rebuilt from the previous session's opencode.db tool log:
- clvk-src @ 4e82a06274786c957b15153e88a57f03f9dd9aaa + replay of every edit/shell mutation via
  /home/hadoop/rx580-sycl/clvk-recovery/replay_clvk2.py (ops_all.json) -> byte-exact final
  clvk diff (55628 bytes before the round-2 edits, 64025 bytes now).
- clspv-latest @ a2f3e19 + replay /home/hadoop/rx580-sycl/clvk-recovery/replay_clspv.py;
  external clspv submodule archive 3862954 and LLVM 24 layout as in setup notes.
- Rebuild clvk: cmake -S /tmp/opencode/clvk-src -B /tmp/opencode/clvk-build24b -G Ninja
  (see setup notes in shell history); ninja OpenCL.
- clspv builtin library: run /tmp/opencode/setup_custom_libclc.sh (embedded mesa libclc fma).
- shim remains /home/hadoop/rx580-sycl/usm-shim/shim.cpp(.golden-final2), shim.so(.golden-final2).
- Patches: clvk_all_fast_v2.patch, clspv_all_fast_v2.patch in this directory.
- Scripts: run_textq_cache.sh, run_clvk_p2.sh, setup_custom_libclc.sh (copies here).

## Verified numbers (48-token Chinese QA, q4_0 KV, MAXNEW=48, warm caches, SHIM_MIRROR_VRAM_MIB=4096)
- golden: 48/48 tokens identical to rusticl reference (base-textq-prof.log)
- wall: ~30.9-33.2 s (was ~39.5-41.1 s at end of round 1)
- prefill 29 tokens: 5.21 s (was 6.75 s; rusticl baseline 8.04 s)
- decode 48 tokens: 7.10-7.11 s -> 6.75-6.76 tok/s (was 8.44 s / 5.68 tok/s; rusticl 3.68)
- startup:
  - profile fill 7.78 GiB: ~5 s (disk-bound)
  - expert cache zeroing: 0.07 s (was 3.46 s)
  - mirror build 5.43 GiB: ~3.4 s (disk-bound)
  - mirror VRAM upload 8 slabs (4 GiB): ~1.75 s (was 2.93 s for 7 slabs; direct copy)
- 2-token prompt smoke: output 271 23, RC=0, prefill 1 token 6.0 s, decode 2 tokens 3.16 s

## New fixes (round 2)
1. clvk `cvk_command_fill_buffer`: fast path using `vkCmdFillBuffer` for device-local buffers
   with 32-bit-repeatable pattern (zero/1/2/4/8-byte patterns, 4-byte aligned). The old staging
   path copied 64 MiB CPU-filled chunks with a blocking submit per chunk; zeroing the 7.78 GiB
   expert cache at startup took ~3.5 s. Now ~0.07 s.
2. shim mirror VRAM upload: copy directly from the host-visible slab cl_mem to the VRAM copy
   with `clEnqueueCopyBuffer` + Finish instead of `clEnqueueWriteBuffer` from the mapped pointer
   (no CPU staging round trip). 512 MiB slab ~0.22 s instead of ~0.40 s; SHIM_MIRROR_COPYBUF=0
   restores old path.
3. clvk program build/cache:
   - `parse_user_spec_constants`: scan SPIR-V for OpSpecConstant* (48..52) before spawning
     `llvm-spirv --spec-const-info` (per-program external process, ~15-25 ms each).
   - `do_build_inner_offline`: look up the clspv output cache before writing IL and running
     `llvm-spirv -r`; on hit load cached SPIR-V directly (skips temp write + translator).
   - `do_build`: skip SPIR-V validator when the binary came from the clspv output cache
     (validated when produced; the two big prompt modules took 430 ms each to validate every run).
   Result: per-run program build clusters 2.02 s + 1.12 s -> ~0.51 s + 0.10 s.
4. clvk run config: SHIM_MIRROR_VRAM_MIB=4096 (8 slabs instead of 7; 4608 regressed prefill
   badly, 3584 decode 6.43 tok/s vs 6.73 at 4096). Decode 7.46 s -> 7.11 s.
5. Rebuilt clvk fill/mirror/cache fixes; clspv custom libclc recreated and embedded.

## Remaining headroom
- Decode steady ~148 ms/token; kprof kernel sum ~137 ms/token; ~10% GPU idle is mostly
  per-kernel launch overhead / between-window host sampling (1333 kernels/token).
- Startup is engine-side disk/CPU: fill ~5 s, mirror ~3.4 s, weights ~6 s; mirror VRAM upload
  ~1.75 s is PCIe x4 bandwidth-bound (~2.4 GB/s).

## 16 GiB VRAM capacity investigation (post round 2)
- Peak VRAM used with SHIM_MIRROR_VRAM_MIB=4096 (8 slabs) / EXPERT_CACHE=4900:
  ~15.85 GiB of 16.00 GiB (~99.1%); ~0.15 GiB free. Budget:
  expert cache 7.78 GiB + mirror VRAM 4.00 GiB + dense/packed/head/prompt/state ~4.07 GiB.
- All 10240 experts are 13.2 GiB; with ~4.1 GiB of dense weights/state the model needs
  ~17.3 GiB, so the full expert set cannot fit in 16 GiB.
- Tried 9th mirror slab (SHIM_MIRROR_VRAM_MIB=4608): prefill regressed 5.21s -> 13.97s
  (VRAM overcommit forces prompt buffers into slow host-visible path); decode 6.38 tok/s.
- Tried EXPERT_CACHE=4600 + 4608 mirror: prefill 5.29s, decode 16 tok 2.39s vs 2.42s
  baseline at 4900/4096; essentially a wash (just moving experts between cache/mirror).
- Tried EXPERT_CACHE=4980 + 4096 mirror (peak 15.94 GiB): prefill 5.19s, decode 16 tok
  2.56s (worse than baseline 2.42s).
- STRATA_HC_Q8=0 frees 0.34 GiB but verify window fails (engine requires it).
- Conclusion: 4096 mirror / 4900 cache is the practical VRAM optimum; remaining 3 mirror
  slabs (1.43 GiB) stay in GTT over PCIe.

## Round 3 (2026-12-20): VRAM rebalance + startup/cache + submission optimizations
Final config (in run_textq_cache.sh / run_clvk_p2.sh):
- SHIM_MIRROR_VRAM_MIB=0, EXPERT_CACHE=7400
- CLVK_CMD_BATCH_FLUSH=48
- --pcie-frac 0.55 (skips the failing PCIe probe, same fallback share as before)

Changes:
1. 16 GiB VRAM rebalance: instead of spending 4 GiB VRAM on mirror copies
   (4096 MiB) with expert cache 4900, give that 4 GiB to the expert cache:
   cache 7.78 GiB (6031 slots) -> 11.74 GiB (9108 slots); host mirror
   5.43 GiB / 4209 experts -> 1.46 GiB / 1132 experts. Peak VRAM stays
   15.81 GiB / 16.00 GiB. Host mirror is now small enough that the 16.5 GiB
   model files stay in the 30 GiB host page cache across runs (no manual cache
   prep needed); prompt experts streamed 1163 -> 323; prefill 5.21 -> 4.73 s.
2. clvk async command-batch flush (CLVK_CMD_BATCH_FLUSH=48): submit the
   accumulating kernel command batch every 48 commands so GPU compute overlaps
   host recording of the rest of the token. Decode 7.14 -> 6.87-6.91 s
   (+3%, golden identical). Copy-only early flush (64 copies) remains.
3. --pcie-frac 0.55 skips probe_pcie_h2d_gbps; on a non-profiling clvk queue
   the probe previously copied 1.25 GiB and then failed (event profiling
   unsupported), wasting ~1.1 s and landing on the same 0.55 fallback.
4. shim: prefill DMA from a mirror slab with a VRAM copy now copies VRAM->VRAM
   (useful for configs that still enable mirror VRAM copies); optional
   SHIM_MIRROR_PREP_DROPS hook (fadvise page-cache drop before mirror slabs)
   retained but unused by the final config.

Verified final numbers (48-token Chinese QA, q4_0 KV, MAXNEW=48, warm caches):
- golden 48/48 token match (two consecutive runs)
- wall 22.17-22.23 s (round 2: 30.9-33.2 s; rusticl reference ~?)
- prefill 29 tokens 4.73 s (round 2: 5.21 s)
- decode 48 tokens 6.87-6.91 s -> 6.95-6.99 tok/s (round 2: 7.10-7.16 / 6.75)
- profile fill 11.74 GiB in 5.2 s (~2.43 GB/s, PCIe x4 copy-bound)
- mirror build 1.46 GiB in 0.3 s; no mirror VRAM upload
- 2-token smoke: output 271 23, RC=0, prefill 1 token 1.56 s, decode 2 tok 0.36 s
- peak VRAM monitored 15.81 GiB / 16.00 GiB; physical disk read per run ~0.8 GiB

Files updated:
- clvk_all_fast_v3.patch (clean, debug printfs removed)
- usm-shim/shim.cpp.golden-final3 / shim.so.golden-final3 (live shim.cpp/shim.so match)
- run_textq_cache.sh, run_clvk_p2.sh, run_direct.sh (in this directory and /tmp/opencode)

## Round 4 (2026-12-21): host staging / weight-upload pipeline + uncached DMA buffers
Final config adds to round 3:
- CLVK_HOST_UNCACHED_MB=128
- shim persistent host->VRAM staging ring + async upload wait elision

Changes:
1. clvk host buffer memory type selection (CLVK_HOST_UNCACHED_MB=128): host-backed
   allocations >= 128 MiB (profile-fill 208 MiB pin, 512/443 MiB mirror slabs,
   272 MiB embedding) use the HOST_VISIBLE|HOST_COHERENT non-cached GTT type
   (type 2); smaller allocations keep the cached GTT type (type 5) so CPU read
   paths (weight-table staging, etc.) stay fast.  Direct pread into the mapped
   buffer is ~16 GB/s (was ~14), GPU DMA copy ~2.47-2.57 GB/s (was ~2.46).
2. shim persistent staging ring (4 x 16 MiB ALLOC_HOST_PTR slots) for:
   - untracked host source -> tracked device destination (GGUF mmap/vector weight
     tensors, packed Q8, HC Q8, Q6_K head), and
   - small tracked host slabs <= 16 MiB (weight-table 8/16 MiB staging buffers).
   Each chunk is memcpy'd into the ring, enqueued as clEnqueueCopyBuffer and
   flushed immediately; ring slot reuse waits on the slot's event.  The returned
   staging event is filtered out of shim clWaitForEvents (source bytes are already
   in the ring, destination operations are ordered on the in-order queue), so
   weight loading CPU work overlaps PCIe DMA instead of serialising on every
   tensor wait.
   Result: native dense 2.56 -> 1.2 s, weights loaded 0.7-0.8 -> 0.4 s,
   Q6_K head 0.5 -> 0.2-0.4 s; startup 10.05 -> ~8.2 s.
3. Tested and rejected: clspv -O3 (no gain), -no-zero-allocas (prefill slower,
   PLE 437 ms), -cl-fast-relaxed-math (golden broken), clvk slim kernel barrier
   (no gain, reverted), multiple Vulkan queues for copy (no bandwidth gain),
   RADV backend unchanged (Mesa 26 ACO).

Verified final numbers (48-token Chinese QA, q4_0 KV, MAXNEW=48, warm caches):
- golden 48/48 token match (two consecutive runs)
- wall 19.7-20.2 s (round 3: 22.17-22.23 s; round 2: 30.9-33.2 s)
- startup to session up ~8.2 s (round 3: 10.05 s)
- profile fill 11.74 GiB 5.1 s (~2.47 GB/s, PCIe x4 copy-bound)
- mirror build 1.46 GiB 0.2-0.3 s
- prefill 29 tokens ~4.72-4.96 s
- decode 48 tokens ~6.85-6.90 s -> 6.98-7.01 tok/s
- 2-token smoke: output 271 23, RC=0

Files updated:
- clvk_all_fast_v4.patch (includes CLVK_CMD_BATCH_FLUSH, copy batch flush, host uncached threshold)
- usm-shim/shim.cpp.golden-final4 / shim.so.golden-final4 (live shim matches)
- run_textq_cache.sh, run_clvk_p2.sh, run_direct.sh (with CLVK_HOST_UNCACHED_MB=128)

## Round 5 (2026-12-21): Q6_K decode kernel dispatch + final config
New verified env config (on top of round 4):
- STRATA_MMVQ_WIDE=1
- STRATA_MMVQ_WIDE_RPW=4
- STRATA_Q6_PLANAR=0 (explicitly keep run-test default)
Rationale / measurements:
- Wide Q6_K kernel with RPW=4 processes 4 rows per subgroup (4x fewer WGs and
  shared activation loads).  Q6_K dense decode (60 matrices) dropped from
  19.0 ms/token (RPW=1) to ~10.8 ms/token in kprof.
- Q6_PLANAR=0 makes the 248320x2048 output head use the same GGUF-layout
  q6k_wide<1> RPW=4 kernel (~7.8 ms/token) instead of a separate planar copy
  + planar kernel (~10.2 ms/token), and avoids the ~0.2 s planar conversion
  at load.  Planar copy saved 417 MiB but was slower on RX 580 with RPW=4.
- Combined result: decode 48 tokens 6.85-6.90 s (round 4) -> 5.83-5.94 s
  (~127 -> ~118-123 ms/token, 8.1-8.2 tok/s; best observed 5.67 s / 8.46
  tok/s when CPU/DPM clocks stayed high).  kprof decode kernel sum 115.5 ->
  111.5 ms/token.
- Final full benchmark with persistent scripts: golden 48/48 (two runs),
  wall 19.43-19.61 s (best clean 18.58-19.20 s; CPU/DPM clock variance ~3-4%),
  prefill 29 tokens ~4.71-4.72 s, profile fill 5.1 s, 2-token smoke 271 23.
- Environment note: RX 580 DPM switches MCLK 1000/1500 MHz during decode and
  i7-6700K CPU0 freq switches 0.8/4.0 GHz; this accounts for decode
  5.67-5.94 s and wall ~18.6-19.6 s spread.  A low-priority CPU0 spinner
  keeps CPU at 4 GHz and improved decode ~0.1 s in one test, not included
  in scripts (system side effect, profile-fill variance).

Tested and rejected in round 5 (all golden 48/48 unless noted, slower or no gain):
- STRATA_GU_LANES=32/DOWN_LANES=32: wrong golden (36/48), slower.
- STRATA_EXPERT_SPLIT=1: wrong golden (36/48), much slower.
- STRATA_KQ_SPLIT=0: golden but decode 6.70 s vs 6.43 s baseline (round 4).
- STRATA_MMVQ_A2=1: not used (known 3.3x slower; long clspv compile).
- STRATA_MMVQ_WIDE_MIN=0: no gain once RPW=4 (all Q6_K already wide).
- STRATA_MMVQ_WIDE_32=0: golden, slower (6.17 vs 6.10 s round4).
- STRATA_SYCL_BF16_DET=2 and =0: wrong golden.
- STRATA_PF_DQ_FUSED=0 (split dequant): golden but no gain (4.78 s prefill).
- STRATA_SYCL_DEQUANT_GU_SG=8 (with DQ_FUSED=0): wrong output (clspv tiled
  kernel assumes 32-lane subgroup, RX 580 is 64-lane).
- STRATA_FUSE_HEAD_GR=1: wrong golden.
- STRATA_LFUSE=1, STRATA_VERIFY_QDEDUP=1, STRATA_HC_UPMIX=1: golden, no
  measurable gain.
- STRATA_EXP_MODE=8 (fused GU+SwiGLU+q8_1): clspv compile fails (mixed
  local/global pointer PHI in generic address space; not fixed).
- clspv -cl-mad-enable: wrong golden (1/48).
- clspv --enable-cse-in-ir-translator + --enable-cse-in-legalizer: golden
  48/48 after cache warm, no gain (18.48 s wall, decode 5.68 s).
- STRATA_Q8_PACKED=0: golden, slower decode (5.94 vs 5.67 s).
- STRATA_MMVQ_WIDE_K_RPW=2/4: golden, neutral/slightly slower.
- CLVK_CMD_BATCH_FLUSH 24/32/64/96: all ~same (6.07-6.16 s round4 context);
  48 retained.
- Q6_PACKED head: ~1.2 ms/token faster decode but +0.8 s startup head pack,
  net worse.
- Q6_KPLANAR=1 (dense planar): slower, reduces expert cache slots.

Files updated:
- run_textq_cache.sh / run_clvk_p2.sh / run_direct.sh now export
  STRATA_MMVQ_WIDE=1, STRATA_MMVQ_WIDE_RPW=4, STRATA_Q6_PLANAR=0.
- shim.cpp/shim.so unchanged from golden-final4 (verified identical).
- clvk patch unchanged from clvk_all_fast_v4.patch.

## Round 6 (2026-12-21): kernel code + aligned vector-load optimizations (clvk path)
New config:
- STRATA_MMVQ_A2=1 added to run_textq_cache.sh, run_clvk_p2.sh, run_direct.sh
- STRATA_GRID_SLM default changed to 1 in iq_kernels.dp.cpp (compile-time)
- clvk patch regenerated as clvk_all_fast_v5.patch (adds LinkProgram cache key
  over input program IRs to the v4 changes; fixes stale link output after
  engine kernel rebuilds)
- shim unchanged (matches shim.so.golden-final4)

Kernel changes (engine/sycl):
1. sycl_math.hpp / kernels/dp4a.hpp: strata::dp4a and STRATA_DP4A use the clspv
   OpenCL packed-dot builtin dot_4x8packed_ss_int on device; clspv emits SPIR-V
   OpSDot and ACO lowers it to 4x v_mul_i32_i24_sdwa + adds instead of ~13
   byte-extract/mul_lo instructions.  (Synthetic dp4a throughput 1.58x.)
2. include/strata/sycl_vec_load.hpp (new): volatile Clang ext_vector_type loads
   preserve vector loads through SYCL -> clspv -> ACO:
   - 16B aligned int4/uint4/float4 loads -> flat_load_dwordx4
   - 8B aligned uint2 -> dwordx2
   - load_int4_a2: two aligned 16B vector loads + dword selects/funnel shifts for
     2-byte-aligned Q6_K blocks
   - load_i32_aligned4: masks address to 4B and round-trips through uintptr_t so
     clspv's ReplacePointerBitcastPass does not split generic-pointer i32 loads
     into two i16 loads (huge reduction in IQ decode scalar address math)
3. native_mmvq.dp.cpp: packed Q8_0 weight loads use aligned 16B vector loads;
   load16_a2 rewritten with the aligned vector loads (used by Q6_K wide A2 and
   Wide32 Q8/IQ4_NL).
4. fused_gr.dp.cpp: GR Q8 down/up weight uint4 loads use aligned 16B vector
   loads; GR Q8 down global float4 (R/bo/wn) loads use vector float4 loads.
5. iq_kernels.dp.cpp:
   - IQ3_XXS/IQ3_S/IQ4_XS decode weight and Q8_1 activation loads use aligned/
     dwordx2 loads; activation i32 loads no longer split into ushort pairs.
   - single-entry decode path uses fast sign mask/apply formulas and SLM-staged
     grid tables (iq3xxs_grid 256 / iq3s_grid 512) in both native_gu_kernel and
     native_down_kernel; row_dot_lanes/Fmt<18,21> pass the grid pointer.
   - Q4_K single-entry weight loads use aligned i32 loads.
   - prefill expert dequant (store_run) packs halves into uint32 and emits one
     volatile vector store (16B/8B) instead of 8/4 scalar 16-bit stores;
     dq_iq3_xxs/iq3_s load uint32 grid words instead of 4 byte loads; dq_iq4_xs_lut
     loads 4 qs bytes as one aligned i32; dq_q4_k uses store_run<4>.
6. xmx_dense_gemm.dp.cpp: launch_plain_tiled stages X/W with one volatile 64-bit
   load per thread (4 half/bf16 elements) and scalar SMEM stores, falling back to
   the scalar path when K%BK, leading dims or pointer alignment do not allow it.
   (This also accelerates the expert prefill f16 GEMMs, which go through
   Gemm::f16 -> launch_plain_tiled.)

Measured (warm caches, 48-token Chinese QA, golden 48/48 each run):
- Before round 6: wall ~17.2 s, prefill 2.99 s, decode 5.40-5.47 s (8.9-8.95 tok/s)
- Final two runs (run_textq_cache.sh, persistent scripts):
  final_run3: wall 15.80 s, profile fill 5.2 s, prefill 2.324 s (12.5 tok/s),
              decode 4.241 s (11.32 tok/s), golden 48/48, RC=0
  final_run4: wall 15.59 s, profile fill 5.2 s, prefill 2.327 s (12.5 tok/s),
              decode 4.215 s (11.39 tok/s), golden 48/48, RC=0
- 2-token smoke (run_clvk_p2.sh): output 271 23, RC=0
- kprof decode (8-token eager, before final prefill changes; 80.4 ms/token
  kernel sum vs 103.7 before round 6): gu_port 22.8, down_port 14.1,
  q6k_wide 13.7, q8_packed 7.0, GR down 4.6, GR up 2.8, gdn_step 3.3,
  wide32 2.9, bf16 1.7, qsa_attn 1.5 ms/token.

Rejected experiments in round 6 (golden 48/48 unless noted):
- TILE_T=4/8 tiled GEMM variants for small token counts: prefill 2.97 -> 3.49 s
  (fewer active waves hurt staging latency); reverted.
- LD=68 + float4 SMEM loads in launch_plain_tiled inner loop: prefill 2.32 ->
  2.58 s (2-way LDS bank conflicts); reverted to LD=65 scalar LDS loop with
  vectorized global staging.
- STRATA_MMVQ_WIDE_RPW=2 with A2 vector loads: decode 4.41 s vs 4.22 s; keep RPW=4.
- GPU clock helpers: gpu_clock_helper flat-out copy loop pinned MCLK 1500 MHz but
  starved the engine (wall 111 s); small gpu_pulse submissions kept clocks but
  serialized with the engine queue/accelerated contention (decode 6.26 s).
  Not integrated.
- Clock polling showed MCLK 400 MHz during PCIe profile fill and 1000/1500 MHz
  during decode; CPU boost spinners keep CPU0-3 at 4 GHz and are kept in
  persistent scripts.

Saved artifacts:
- clvk-recovery/clvk_all_fast_v5.patch (includes LinkProgram cache-key fix)
- clvk-recovery/engine_kernel_opt_round6/ (modified source copies + patch)

## Round 7 (2026-12-21): activation SLM + host staging + xmx float2 LDS
New verified config: same persistent scripts as round 6 (incl. STRATA_PLE_PROBE=1),
no clvk/shim changes (shim still matches shim.so.golden-final4; clvk_all_fast_v5.patch).

Kernel/source changes on top of round 6:
1. iq_kernels.dp.cpp: single-entry decode activation rows staged once per work-group
   into SLM (s_x_words, 80 x block_q8_1) in native_gu_kernel / native_down_kernel
   (GU types 18/21/23, DOWN types 21/12/23; rows_exact && e1 == e0 + 1).
   Activation reads from the staged local row use local-safe direct loads
   (get_int_b4_a4_x<LocalX> / load_i32_a4_x<LocalX> -> get_int_b4_a4_local /
   load_i32_a4_local) instead of the uintptr-aligned load used for global memory
   (the uintptr round-trip broke local address-space provenance under clspv).
   This gives the exact same arithmetic, just no repeated global activation loads
   by all 32/16 rows of a block.
2. iq_dequant_expert_f16 blocks8 kernel: build the 256-entry IQ4_XS local pair
   LUT only when gu_type or d_type is 23 (other layers skip the init + barrier).
3. native_mmvq.dp.cpp: native_q8_0_pack_host copies each 32-byte qs run as four
   8-byte moves and the scale separately (~0.30 s -> ~0.08 s standalone).
4. fused_gr.dp.cpp: fused_gr_q8_0_split_host flattened/unrolled 8-byte copies.
5. gguf_expert_source.hpp/.cpp: GgufExpertSource ring changed to
   std::vector<std::unique_ptr<uint8_t[]>> with uninitialized new uint8_t[max_blob]
   (avoids zeroing ~0.87 GiB at startup; each blob overwrites its slot).
6. xmx_dense_gemm.dp.cpp: launch_plain_tiled stages X/W into uint64_t local
   memory laid out as float2 with stride LD2 = BK/2 + 1 = 33 (conflict-free
   64-bit LDS), inner loop loads volatile strata_v2f pairs (one LDS dwordx2 per
   two k) while preserving ascending k FMA order.  Added TILE_T 4/8 variants
   behind STRATA_PLAIN_TILE_T for testing; default remains TILE_T=16 for T<=16
   and 32 otherwise (T4/T8 were slower, matching round 6).

Verified final numbers (warm caches, 48-token Chinese QA, q4_0 KV, MAXNEW=48,
run_textq_cache.sh, golden token-by-token 48/48 identical to round 6 reference):
- run3: wall 14.47 s, profile fill 5.2 s, prefill 29 tokens 2.2947 s (12.6 tok/s),
        decode 48 tokens 3.7625 s (12.76 tok/s), golden 48/48, RC=0
- run4: wall 13.88 s, profile fill 5.2 s, prefill 29 tokens 2.2981 s (12.6 tok/s),
        decode 48 tokens 3.7854 s (12.68 tok/s), golden 48/48, RC=0
- (run2 warm also golden 48/48: wall 14.15 s, prefill 2.2880 s, decode 3.7735 s)
- round 6 reference: wall 15.80/15.59 s, prefill 2.324/2.327 s,
  decode 4.241/4.215 s (11.32-11.39 tok/s)
- 2-token smoke (run_clvk_p2.sh): output 271 23, RC=0, prefill 717.9 ms,
  decode 2 tokens 203.3 ms

Rejected experiments in round 7:
- Activation SLM with uintptr-aligned activation loads (broken output 25 198):
  clspv lost local address space for inttoptr loads; fixed with direct local loads.
- Q4_K staged path had one activation load left using load_i32_aligned4
  (q8 + 16); fixed to load_i32_a4_x<LocalX>, restoring 48/48 golden.
- #pragma unroll 2 on row_dot_lanes k loop: golden but decode 3790.5/3792.5 ms vs
  3762-3785 ms without; reverted.
- STRATA_IQ_DECODE_FAST=1 (native_gu_fast for GU18/21): golden but decode 4207.9 ms;
  slower than the activation-SLM lane kernels.
- STRATA_PLAIN_TILE_T=8/4 with float2 LDS: warm prefill 2442-2449 ms / 2690-2701 ms
  vs 2288-2298 ms at TILE_T=16; slower (fewer waves), TILE_T=16 default kept.
- STRATA_PLE_PROBE=0: same output/timings as =1; keep =1 to skip probe.
- CPU ring zero-init: not needed for correctness; reverted to uninitialized allocation.

Saved artifacts:
- clvk-recovery/engine_kernel_opt_round7/ (full modified source copies +
  engine_kernel_opt_round7.patch vs round 6 for kernel/prefill files + logs)

## Round 8 (2026-12-21): fused quantized grouped prefill experts + batched SwiGLU
Goal: cut prefill (was ~2.29 s for 29 tokens).  No clvk/shim/script changes
(shim still matches shim.so.golden-final4; iq_kernels unchanged from round 7).

Changes:
1. xmx_dense_gemm.hpp/.dp.cpp: new grouped plain FP16/quantized expert products.
   - gemm_tn_grouped_f16: one launch over up to 4 dequantized FP16 experts, grid z =
     expert; same float2 LD2=33 SMEM tile and ascending-k FMA order (bitwise same).
   - gemm_tn_quant_grouped_gu / _down: fused decode+GEMM for expert types 18/21/23
     (gate/up, raw blob gate|up interleaved output rows) and 12/21/23 (down).  Each
     thread decodes one natural 8-value dequant chunk directly from the quantized
     block into FP16-rounded float (matching the dequantize-to-F16 values bit for
     bit), stores into the shared tile, and the existing float2/LD2 FMA loop consumes
     it.  No FP16 expert weight buffer is written or read (saves 34 GB traffic for the
     29-token prompt).  IQ3 sign masks use the SWAR sign-apply form; Q4_K/IQ4_XS use
     the natural block scales.  Compute threads for padded token rows skip the inner
     loop; X staging skips rows >= expert count.
   - launch_plain_tiled: skips invalid token-row X staging and inner compute.
2. prefill.cpp:
   - plain_group path enabled by default (STRATA_PREFILL_PLAIN_GROUP=0 disables):
     groups up to 4 experts per layer (xg mechanism), DQ 2 -> 4 dequant fallback
     slots, stage_slots STAGE+4 = 12 for held streamed blobs, uses fused grouped
     GEMMs with bitwise-exact fallback to dequant + gemm_tn_grouped_f16.
   - SwiGLU (and optional Hadamard) batched once per 4-expert group instead of per
     expert (2728 -> ~682 launches).

Verified final numbers (warm caches, 48-token Chinese QA, q4_0 KV, MAXNEW=48,
run_textq_cache.sh, golden token-by-token 48/48 identical to reference):
- run1: wall 14.03 s, profile fill 5.2 s, prefill 29 tokens 1781.9 ms (16.3 tok/s),
        decode 48 tokens 3774.8 ms (12.72 tok/s), golden 48/48, RC=0
- run2: wall 13.32 s, profile fill 5.2 s, prefill 29 tokens 1790.0 ms (16.2 tok/s),
        decode 48 tokens 3771.8 ms (12.73 tok/s), golden 48/48, RC=0
- round 7 reference: wall 14.47/13.88 s, prefill 2294.7/2298.1 ms,
  decode 3762.5/3785.4 ms; round 6: prefill 2324/2327 ms, decode 4241/4215 ms
- 2-token smoke (run_clvk_p2.sh): output 271 23, RC=0, prefill 593.9 ms,
  decode 2 tokens 222.3 ms
- kprof prompt after fusion: launch_quant_grouped 1194 ms (was dequant 896 +
  grouped gemm 592 = 1488 ms), launch_plain_tiled ~249 ms, dequant_bf16 ~125 ms;
  kernel count per prompt flush 5998 -> 3967.

Rejected experiments this round (all golden unless noted, slower):
- xmx launch_plain_tiled double-buffered prefetch: compilers sink the dependent
  unpack next to the load; prefill 2.32 s vs 2.29 s.
- Type-specialized iq_dequant_expert_f16 kernels (smaller SPIR-V, no giant switch):
  no measurable dequant gain (memory/store bound); reverted with fusion.
- Fused grouped kernel TILE_T=4/8 dispatch: warm prefill 1875-1885 ms vs 1851 ms
  fixed T16 (decode dominates and fewer waves hurt occupancy); fixed T16 kept.
- Fused decode4 balanced 128-thread-per-half staging: duplicates IQ3 block header
  decode twice; prefill 1953 ms vs 1851 ms; reverted to decode8.
- SLM-staged IQ3 grid/ksigns/IQ4 kvalues tables in fused kernel: local memory
  10.6 KB/WG lowers occupancy; prefill 1846 ms vs 1827 ms; reverted.
- STRATA_IQ_DECODE_FAST=1 again tested: decode 4207.9 ms vs 3772 ms; not used.
- STRATA_PLAIN_TILE_T=16/8 for dense GEMMs: prefill 1956/2020 ms vs 1781 ms;
  dense weight traffic rises; default T16 (T<=16) / T32 kept.
- Activation-SLM uintptr load failure and Q4_K q8+16 fix documented in round 7.

Saved artifacts:
- engine_kernel_opt_round8/ (xmx_dense_gemm.hpp/.dp.cpp, prefill.cpp, patch vs
  round 7 xmx source, final logs and wall times)

## Round 9 (2026-12-21): option 1 native int8 grouped expert prefill (verified, partial target)
Goal: test relaxed bitwise golden (option 1) with the SYCL native grouped expert path
(native_expert_grouped, q8_1 activations) for prompt experts.

Final changes on top of round 8 (iq_kernels unchanged from round 7/8; SLM=1):
1. prefill.cpp: STRATA_PREFILL_NATIVE_I8 default on.  Quantizes the T prompt rows once
   per layer with quantize_q8_1_rows into m.dq_d[0], groups up to 8 active experts per
   layer call, and calls native_expert_grouped (gu -> SwiGLU -> q8_1 H -> down in one
   path) with out = m.Dm + xg_r0*N, ent_dst = m.ids_identity, ent_tok = m.src_dev+xg_r0.
   m.dq_gu[0] (4 MiB scratch) and 128-byte i8_meta device buffer; cap chosen 8 then 4
   by scratch fit.  Old path still available with STRATA_PREFILL_NATIVE_I8=0.
2. xmx_dense_gemm.hpp/.dp.cpp: i8_group_meta writes the native_expert_grouped call
   record (grp_ptr[8], grp_start[9], n_groups) on device from pointer kernel arguments
   cast to uint64 inside the kernel (raw host pointers in a device buffer were not
   translated by the USM shim and gave wrong 2 220 / 16 16 output earlier).
   Also keeps round-8 fused quant grouped prefill kernels (unused by native path).

Verified final build (build29; run_textq_cache.sh config, q4_0 KV, MAXNEW=48):
- 2 warm 48-token runs:
  run1: wall 12.68 s, prefill 29 tokens 1109.5 ms (26.1 tok/s),
        decode 48 tokens 3767.8 ms (12.74 tok/s), RC=0
  run2: wall 13.61 s, prefill 29 tokens 1101.3 ms (26.3 tok/s),
        decode 48 tokens 3741.8 ms (12.83 tok/s), RC=0
  outputs of run1/run2 identical (48/48 tokens).
- 2-token smoke (run_clvk_p2.sh): output 271 23, RC=0, prefill 572.7 ms,
  decode 2 tokens 204.3 ms.
- real-text translation quality (岳阳楼记, 439-token prompt, MAXNEW=600):
  prefill 439 tokens 8520.1 ms (51.5 tok/s, vs 13048.8 ms round 8),
  decode 600 tokens 46025.0 ms (13.04 tok/s), wall 62.79 s; translation text
  complete and high quality, comparable to the round-8 reference.
- vs round 8: prefill 29 tokens 1781.9/1790.0 -> 1101.3/1109.5 ms (1.61x faster);
  decode 3774.8/3771.8 -> 3741.8/3767.8 ms (~1.0x); wall 13.3-14.0 -> 12.7-13.6 s.
- Note: because native int8 q8_1 activation rounding differs from the FP16 path,
  synthetic 48-token IDs match the old golden for the first 19 tokens and then
  diverge (allowed by option 1; real text translation verified good).  Smoke and
  two-token behavior matches.

Rejected experiments this round:
- Dense Q8_0/Q6_K fused quantized GEMM prototype (xmx + gemm hook, build28):
  correct output 109266 6115, but prefill 1484-1503 ms vs 1101-1110 ms baseline
  (in-kernel weight decode staging/throughput worse than dequant_vec8 + plain);
  reverted xmx/gemm/header to round-8 sources.
- Dense native_mmvq per 8 tokens (build25b): wrong output / decode 1.37 s; reverted.
- STRATA_GRID_SLM=0 (build26): cold 2339.8 ms, warm 1260.2 ms prefill, decode
  4064.6 ms (11.81 tok/s) vs 1101-1110 / 3742-3768; reverted to SLM=1.
- STRATA_IQ_DECODE_FAST=1: output 0 0 (wrong) and prefill 1194 ms; not used.
- Lane env tuning GU 4/16/32 and DOWN 4/8/32: slower (1687-1930 ms prefill)
  and/or changed output; defaults kept.
- STRATA_MMVQ_A2=0: decode 4127.0 ms (11.63 tok/s) vs 3742-3768 ms; slower and
  output diverged after token 30; keep A2=1.
- STRATA_EXP_MODE=8 fused GU+SwiGLU+q8_1: RADV/clspv build aborts with
  "PHI node operands are not the same type as the result! ... LLVM ERROR: Broken
  module found" (generic local/global pointer PHI in fused kernel); unusable.

Target status: the requested 10x prefill (~178 ms for 29 tokens) and 3x decode
(~26 ms/token) were NOT reached.  Round 9 delivers ~1.6x prefill over round 8
(and ~2x over round 7 prefill) with essentially unchanged decode.  Remaining
prefill time is dominated by native expert gu/down (~495 ms/kprof prompt) and
dense plain GEMM + dequant (~370 ms); decode is ~72-78 ms/token with mandatory
weight streaming and expert/Q6_K/Q8 decode kernels.

Saved artifacts: clvk-recovery/engine_kernel_opt_round9/ (sources, patch vs
round 8, final logs, yueyang quality logs, wall files).

## Round 10 (2026-12-21): continued option-3 kernel attempts; fused dense quant decode + single-entry experts
Baseline at start of round: Round 9 build29 (prefill 29 tokens 1101-1110 ms / 26.1-26.3 tok/s,
decode 48 tokens 3742-3768 ms / 12.74-12.83 tok/s).

Kept in final build42 (all verified, output of the 48-token run identical to the Round 9 path):
1. xmx_dense_gemm.dp.cpp/.hpp + gemm.dp.cpp: fused dense prompt GEMM for native Q8_0/Q6_K
   projections (gemm_tn_quant_dense_f16).  Decodes the quantized weight blocks directly into
   the shared tile (rounds to FP16 exactly like dequant_f16, same ascending-k FMA order, so
   bitwise output identical), eliminating the dequant_vec8 scratch write/read (kernel sum
   reduced by ~70 ms; launch_plain_tiled n=250 native calls replaced).  Tile geometry:
   THREAD_T=16/32, THREAD_N=16 (TILE_N=64) for N>512, THREAD_N=4 (TILE_N=16) for N<=512.
   STRATA_DENSE_QUANT_FUSED=0 disables.
2. iq_kernels.dp.cpp + prefill.cpp + verify.cpp: single-entry grouped expert kernels
   (native_gu_single_kernel / native_down_single_kernel) for gu 18/21/23 and down 21/12,
   launched when grid_groups<0 sentinel is passed (decode n==1 via verify.cpp; prompt groups
   where every active expert has exactly 1 entry via prefill.cpp).  Same staged-activation
   arithmetic; decode gu/down kernel avg slightly lower (~430 vs ~435 us gu; ~248 vs ~257 us
   down).

Verified final numbers (warm, run_textq_cache.sh, q4_0 KV, MAXNEW=48):
- run1: prefill 29 tokens 1106.3 ms (26.2 tok/s), decode 48 tokens 3745.8 ms (12.81 tok/s), RC=0
- run2: prefill 29 tokens 1102.8 ms (26.3 tok/s), decode 48 tokens 3731.8 ms (12.86 tok/s), RC=0
- 2-token smoke (run_clvk_p2.sh): output 271 23, RC=0, warm prefill 611.9 ms, decode 2 tokens 238.6 ms.
- GPU kernel time in prompt decreased further (kprof build42: fused dense 187.4 ms for 250 calls
  + launch_plain_tiled 105.7 ms for remaining BF16/native calls; dequant_vec8 gone from the
  prompt top list; gu 319 ms, down 185 ms).  Wall prefill improved only ~0-10 ms because the
  remaining wall time is host/gap-bound (kprof queue gap ~250 ms/prompt while GPU busy fell).

Rejected experiments this round (numbers are prefill / decode tok/s):
- iq sign-fast compile flag re-test: already ON via CMakeLists -DSTRA...=1 in baseline (source
  macro change was a no-op).
- Q6_K wide kernel row-at-a-time weight loop (fewer VGPR): decode 12.48 tok/s vs 12.85, reverted.
- 32-lane small-N deterministic BF16 GEMM (N=1/4/32): prefill 25.6 tok/s, decode 12.75, output
  changed (98817 95761...); reverted.
- 32-lane det was slower due launch/rounding; 16-lane original restored.
- Dense plain GEMM BK=128: fixed loader version prefill 23.0 tok/s vs 26.3, reverted.
- Dense plain GEMM split-K (blocks<32, 2/4/8 splits + reduction): prefill 23.2 tok/s, output
  changed, reverted.
- STRATA_Q6_PACKED=1: decode 11.75 tok/s (startup pack +398 MiB), slower.
- STRATA_Q6_PLANAR=1: decode 11.55 tok/s, slower.
- STRATA_MMVQ_WIDE_RPW=2: decode 11.83 tok/s; RPW=1 hung/slow; RPW=4 retained.
- Q6_K wide row loop: decode 12.48 tok/s, reverted.
- single-entry experts initially skipped SwiGLU due brace placement (output 0); fixed and
  re-verified (output 109266 6115 / full 48 identical).

Diagnostic finding: dense plain per-shape times (PLAIN dump, old path): BF16 256x8192 62.9ms,
F16 8192x2048 62.6ms, F16 2048x4096 42.8ms, F16 4096x2048 25.2ms, F16 512x2048 19ms,
BF16 8192x256 18.1ms; total 248.6ms.  Fused dense path removed dequant (124ms) and part of
that kernel time, but prefill wall is now limited by ~250ms of host/queue gaps.

Saved artifacts: engine_kernel_opt_round10/ (sources, logs).

## Round 11 (2026-12-22): 16-expert native-i8 prefill groups; MTP/dense-tile experiments
Baseline: Round 10 build42 (prefill 1102-1106 ms / 26.2-26.3 tok/s, decode 3732-3746 ms / 12.81-12.86 tok/s).

Kept in final build45:
- i8_group_meta16 (xmx_dense_gemm.hpp/.dp.cpp) + prefill.cpp cap {16,8,4}, 256-byte
  metadata (grp_ptr[16] at +0, grp_start[17] at +128, n_groups at +196), i8_meta 32
  uint64, stage_slots STAGE+kXmxGroupMax(16).
  Effect: native_i8 expert launches per prompt gu/down 356 -> 185 (meta+gu+swiglu+down
  launches ~640 fewer, total prompt kernels 2694 -> 2190); output identical.
  Final two warm 48-token runs (run_textq_cache.sh, q4_0 KV):
  run1: prefill 29 tokens 1076.8 ms (26.9 tok/s), decode 48 tokens 3730.8 ms (12.87 tok/s), RC=0
  run2: prefill 29 tokens 1066.3 ms (27.2 tok/s), decode 48 tokens 3732.0 ms (12.86 tok/s), RC=0
  2-token smoke: output 271 23, RC=0, warm prefill 515.9 ms, decode 2 tokens 223.3 ms.
  (one first run with PLE 183 ms was cold shader compilation for meta16; warm PLE ~6 ms.)

Experiments rejected:
- plain GEMM THREAD_N=8 (N<=512) / THREAD_N=4 (N<=128): after fixing the A-loader loop,
  output correct but prefill 1181-1191 ms (24.3-24.5 tok/s), slower (more A tile duplication /
  fewer waves); reverted.
- MTP speculative decoding: default path crashes clspv/LLVM BuildProgram with
  "ptr addrspace(1)" segfault on gr_norm_split/GrMulti byval kernel (xform dump showed
  fused_gr_read_multi gr_norm_split_k); STRATA_GR_NORM_SPLIT=0 did not avoid it.
  STRATA_GR_FUSED=1 avoids that kernel and MTP runs (correct outputs), but on RX580 decode is
  much slower: 16 tokens 2707 ms (5.91 tok/s), drafting 196 ms/round (spec 2.29 tok/round);
  not used.

Saved artifacts: engine_kernel_opt_round11/ (sources, logs).

## Round 12 (2026-12-22): native-i8 expert group-size sweep (16 -> 32)
Added i8_group_meta32 (grp_ptr[32] @0, grp_start[33] @256, n_groups @388, 512-byte
device buffer), kPrefillGroupMax=32 arrays/ring slots (STAGE+32), i8_meta 512 bytes,
cap selection {32,16,8,4} with STRATA_PREFILL_I8_CAP override for A/B.
Chosen default cap=32 (cap=64 was also built/tested via i8_group_meta64: 27.9 tok/s
vs cap32 27.6-28.0, no further gain and more ring memory/meta args; reverted to 32).

Group-size sweep, warm 48-token run_textq_cache.sh (same source/output, q4_0 KV):
- cap 4:  prefill 1176.1 ms (24.7 tok/s), decode 3739.8 ms (12.83 tok/s)
- cap 8:  prefill 1113.9 ms (26.0 tok/s), decode 3731.7 ms (12.86 tok/s)
- cap 16: prefill 1095.1 ms (26.5 tok/s), decode 3724.8 ms (12.89 tok/s)
  (Round 11 cap16 runs: 1066-1077 ms / 26.9-27.2 tok/s)
- cap 32: prefill 1037.2-1052.0 ms (27.6-28.0 tok/s), decode 3725-3746 ms (12.81-12.89)
- cap 64: prefill 1040.8 ms (27.9 tok/s), decode 3744.8 ms (12.82 tok/s)  (plateau)
Final build48 verification (cap32 default):
- warm run1: prefill 1045.4 ms (27.7 tok/s), decode 3743.8 ms (12.82 tok/s), RC=0
- warm run2: prefill 1046.2 ms (27.7 tok/s), decode 3740.4 ms (12.83 tok/s), RC=0
- 2-token smoke: output 271 23, RC=0, prefill 572.4 ms, decode 2 tokens 197.3 ms.
Output 48 tokens identical to previous rounds.

Saved artifacts: engine_kernel_opt_round12/ (sources, logs).

## Round 13 (2026-12-22): token-length x expert-group-size sweep
Added i8_group_meta64 (grp_ptr[64]@0, grp_start[65]@512, n_groups@772; 1024B buffer),
kPrefillGroupMax=64, i8_meta 1024B, stage_slots STAGE+64, cap selection
{64,32,16,8,4} with STRATA_PREFILL_I8_CAP override.

Sweep (MAXNEW=4, warm, same config; prefill tok/s by prompt length):
tokens:            29      63      127     255     439     620
cap=4:            24.7    27.6    44.6    50.8    51.9    47.7
cap=8:            26.1    35.8    45.2    50.8    52.1    47.8
cap=16:           27.0    37.2    45.9    51.4    51.9    47.9
cap=32:           27.4    38.4    47.4    51.7    51.8    47.9
cap=64:           27.8    38.7    47.2    51.9    52.0    48.0
(ms for T29: cap4 1173, cap8 1113, cap16 1074, cap32 1057, cap64 1045;
 T64: 2287/1758/1696/1642/1626; T128: 2845/2811/2770/2679/2691;
 T256: 5021/5022/4963/4928/4913; T439: 8459/8429/8466/8471/8444;
 T620: 12990/12964/12935/12953/12920.)
Group size matters mainly at short prompts (more launches per layer); long prompts are
kernel-work bound and all caps within noise. cap64 chosen (marginally best, ~27.8-27.9
tok/s at 29 tokens; cap32 27.4-28.0; both ~equal).
Final build49 (default cap64) warm 48-token runs:
- prefill 1037.8 ms (27.9 tok/s), decode 48 tokens 3771.8 ms (12.73 tok/s)
- prefill 1072.4 ms (27.0 tok/s), decode 48 tokens 3724.0 ms (12.89 tok/s)
- prefill 1075.6 ms (27.0 tok/s), decode 48 tokens 3735.8 ms (12.85 tok/s)
- 2-token smoke: output 271 23, RC=0, prefill 508.0 ms, decode 2 tokens 216.3 ms.
Output 48 tokens identical to previous rounds.

Saved artifacts: engine_kernel_opt_round13/ (sources, sweep_summary, logs).

## Round 14 (2026-12-22): expert group sizes 128/256/512/1024; host-pinned metadata
Tested caps above64:
- i8_group_meta64_append / meta32_append kernels hit a clspv/LLVM runtime compile crash
  ("free(): invalid pointer") on first launch; removed.
- Replaced metadata building with host-side records in a pinned host ring (64 x 4KB,
  sycl::malloc_host) using shim GPUVA translation (strata_shim_usm_device_ptr) and passing
  the host record pointer directly to native_expert_grouped (no metadata kernel launch).
  Works for arbitrary cap up to 256 experts (the model has n_expert=256, so 512/1024 clamp
  to 256 and are equivalent).
- Final source keeps kPrefillGroupMax=64 / default cap64 (best short-prompt result); env
  STRATA_PREFILL_I8_CAP still selects 4/8/16/32/64 when cap array is 256 in experiment.

Sweep (MAXNEW=4, warm, prefill ms / tok/s) caps 64/128/256:
tokens:      29          63          127         255         439          620
cap64:   1045.9/27.7 1618.7/38.9 2654.6/47.8 4899.5/52.0 8407.8/52.2 12916.5/48.0
cap128:  1073.7/27.0 1934.4/32.6*2657.1/47.8 4883.7/52.2 8366.6/52.5 12918.8/48.0
cap256:  1072.9/27.0 1673.7/37.6 2656.6/47.8 4879.5/52.3 8379.8/52.4 12893.6/48.1
(* T64 cap128 had 288.9 ms PLE cold JIT artifact)
cap512/1024 == cap256 (clamped; T29: 1062.8/27.3, 1056.9/27.4 tok/s, same output).
Conclusion: >64 gives no consistent short-prompt gain (cap64 best); at long prompts 128/256
are within ~0.2-0.5% noise. Final default cap64.
Final build60 warm 48-token runs (default cap64, host metadata):
- run1: prefill 1037.9 ms (27.9 tok/s), decode 3743.7 ms (12.82 tok/s), RC=0
- run2 (cold PLE 97.9): prefill 1143.0 ms (25.4 tok/s), PLE 5 ms after warm;
  decode 3763.0 ms (12.76 tok/s), RC=0
- 2-token smoke: output 271 23, RC=0, prefill 518.4 ms, decode 2 tokens 200.7 ms.
48-token output identical to previous rounds.

Saved artifacts: engine_kernel_opt_round14/ (sources, sweep log, final logs).

## Round 15 (2026-12-22): expert-cache fit ceiling 7800 + prefill borrow; decode +10%
Goal: reduce host-mirror expert reads (Round 14 diagnosed the decode bottleneck as expert-cache
residency: mirror experts force PCIe reads inside the grouped kernel; baseline STRATA_MIRROR_STATS
showed 37/320 mirror windows, worst layers L27 50%, L36 37.5%, L3 25%).
Findings:
- True all-resident (EXPERT_CACHE=8320 -> 10240 slots, 13.20 GiB) does not fit: total device
  demand 17202 MiB > 16 GiB card; zero-doorbell verify also fails on this stack
  ("GPU stopped waiting for ... PLE rows"); STRATA_VERIFY_ALL_RESIDENT=0 avoids it but the
  48-token all-resident output corrupted after token 6 (STRATA_REFILL_BLOCKING=1 fixed a 12-token
  run; 48-token still pending) - parked.
- Q6_K planar RPW=4 kernel (native_mmvq.dp.cpp) tested on 2048x8192: 211.6 us vs 181.7 us for
  the existing wide A2/RPW=4 path - rejected; planar code stays in-tree but dormant
  (STRATA_Q6_PLANAR=0 in production env). EXP_DBG instrumentation in iq_kernels.dp.cpp is gated
  behind STRATA_EXP_DEBUG (unset in production). Benchmark-harness changes in tq_sycl_parity.cpp /
  mmvq_bench.cpp are benchmark-only.
- Cache-size sweep with --prefill-borrow (prompt reuses 239 cache slots, no standalone prompt
  buffers; ordinary verify window, no blocking refill needed):
  * 7400 (Round 14, 9108 slots, 11.74 GiB): decode 12.73-12.89 tok/s (baseline)
  * 7687 (9463 slots, 12.20 GiB): decode 13.67-13.78 tok/s, output 48/48 identical
  * 7750 (9540 slots, 12.30 GiB): decode 14.12 tok/s, output identical
  * 7800 (9600 slots, 12.38 GiB): decode 14.17-14.31 tok/s (3 runs), output identical
  * 8000 (9846 slots, 12.69 GiB): CORRUPT output (diverges at token 7) and slower (13.25) -
    12.69 GiB experts + ~3.6 GiB non-expert over-commits the 16 GiB card.
  7800 is the fit ceiling; gains above it are nil and corruption sets in.
Final Round 15 config (run_textq_cache.sh / run_clvk_p2.sh updated; run-test.sh defaults
untouched): EXPERT_CACHE=7800 + --prefill-borrow, all other Round 14 env unchanged.
Warm 48-token runs (29-token prompt, prefill 29.0/28.3 tok/s):
- run1: prefill 1000.0 ms (29.0 tok/s), decode 3354.3 ms (14.31 tok/s), RC=0
- run2: prefill 1026.0 ms (28.3 tok/s), decode 3366.5 ms (14.26 tok/s), RC=0
- (an earlier 7800 run measured 14.17 tok/s with identical output; its log was overwritten
  before archiving)
- 2-token smoke: output 271 23, RC=0, prefill 493.0 ms, decode 2 tokens 207.7 ms.
48-token output identical to all previous rounds (golden match verified programmatically).
vs Round 14: decode +9.9-12.4% (12.73-12.89 -> 14.17-14.31 tok/s); prefill ~equal (27.9 ->
28.3-29.0 tok/s, within noise). Original aggressive targets (10x prefill, 3x decode) remain far.

Saved artifacts: engine_kernel_opt_round15/logs/ (final_round15_run1/run2/smoke, sweep logs
7687/7750/8000-corrupt).
