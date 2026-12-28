# MiniCPM5 RX 580 SYCL 优化计划与交接记录

更新日期：2026-12-25  
目标：持续提高 RX 580 上 MiniCPM5-15B-A2.5B 的 prefill/decode 吞吐，同时严格保持 P1、P2 对 CPU oracle 的 token 输出一致。

> **2026-12-25 最新状态（先读第 10 节）：** 已验证最佳配置 decode **P1 13.91 / P2 14.03 tok/s**（各 48/48），比 2026-12-24 的 6.29/6.30 提升约 2.2×。新增关键开关：`CLVK_SMALL_GTT_MB=0`（runner 已自动设默认）、`M5_PERM_X=1`、`M5_ROPE_IN_ATTN=1`、`M5_SEP_SILU=1`、`M5_ATTN128=1`；不再使用 `M5_FUSED_PROJ_ROPE`（改走更快的 `M5_FUSED_PROJ + M5_ROPE_IN_ATTN`）。当前快照 `m5_sycl.cpp` sha256=`81079b8bf10302bae353a732b3e0e55da1ab204d2a5508e030ee21403482eea2`，备份 `backups/m5_sycl.cpp.attn128` / `backups/m5_sycl.attn128`。注意 Q4_K_M 模型文件已放到 `/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（sha256 `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`）；原 `/home/hadoop/MiniCPM5-15B-A2.5B-GGUF/` 下的 Q4 文件在本会话接手前已被移走，本会话只负责恢复同哈希副本并放到 `Models/`。`run_p1p2.sh` 默认已指向新路径，也可用 `M5_MODEL=...` 覆盖。

> **接手提示：** 后续模型先读本文件的「当前状态」和「下一步」，再改代码。不要假定最新源码已经编译，也不要把 `M5_PROF` 的 `TOTAL` 当成完整 runner 时间。

## 1. 目标与不可破坏的条件

1. Smoke 的开头 token 锚点必须继续是 **`[33, 354]`**。
2. `run_p1p2.sh` 的 P1、P2 必须各自 **48/48 identical to oracle**。使用项目的 fp32 CPU oracle golden；不要用 llama.cpp 的另一条数值路径替代这项门禁。
3. 不因计算重排“数值接近”就放行。router top-k 是离散放大器，之前仅 1 ULP 的 sigmoid 差异就曾让 P2 后续 token 分叉。
4. 不能把显存容量更大当作 RX 580 更快的证据；只看固定 prompt、固定 token 数的实测吞吐。
5. 不把短 smoke 或单次 profile 的速度当作端到端结论。性能候选至少要有未开启 `M5_PROF` 的 decode 测量；推荐候选需跨 P1/P2 稳定。
6. RX 580 路径要求单一 **in-order** SYCL queue。已有探测记录显示 out-of-order queue 会卡死；不要改成 out-of-order。

## 2. 当前工作区与构建/验证环境

- 工作目录：`/home/hadoop/RX580/m5-sycl`
- runner：`m5_sycl.cpp`、`m5_sycl.hpp`、`m5_sycl_main.cpp`
- oracle/模型读取：`../Strata-main/engine/src/minicpm5/m5_compute.cpp`、`m5_gguf.cpp`
- 本机模型：`/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`
- 构建：`./build_sycl.sh`。脚本使用一次 `/usr/bin/dpclang` source-mode 编译，参数包含 `-O3 -std=c++20 -fsycl -fsycl-device-code-split=per_kernel -ffp-model=precise`（`-O2` 备份在 `/tmp/opencode/build_sycl.sh.bak_O2`）。不要拆 host/device 对象编译，也不要移除 precise FP 或启用 fast-math/FMA。
- 正确性门禁：`./run_p1p2.sh`。脚本固定 oracle golden、模型、runtime 环境，并各生成 48 token。
- Runtime 是 dpclang → SPIR-V → clvk/rusticl → RADV/Vulkan → RX 580；USM shim 为 `/home/hadoop/RX580/usm-shim/shim.so`。运行脚本所需的 ICD、cache、CLSPV 等路径已经写在 `run_p1p2.sh`。
- `/tmp` 是 tmpfs，重启会清空 clvk 构建、cache 和 `/home/hadoop/RX580/golden` golden。2026-12-24 已按 `clvk-recovery` 重建：先应用 `clvk_all_fast_v5.patch` 再手动把 `src/device.hpp supports_fp64()` 改为 `return m_features.features.shaderFloat64;`；clspv 使用 a2f3e19 + `clspv_all_fast_v2.patch`；clvk 用 LLVM24、Vulkan、SPIRV-Tools 构建到 `/home/hadoop/RX580/persist/clvk-build24b`；`/home/hadoop/RX580/persist/icd/clvk.icd` 指向 `libOpenCL.so.0.1`。Golden 可用 `oracle_top5.cpp`（g++ 链接 m5_gguf.cpp/m5_compute.cpp）重新生成到 `/home/hadoop/RX580/golden/p1_m5.txt`、`p2_m5.txt`。
- 持久备份当前在 `/home/hadoop/RX580/m5-sycl/backups/`（含 `m5_sycl.cpp`、`build_sycl.sh`、`m5_sycl`），不要把唯一备份只放 `/tmp`。
- `/home/hadoop/RX580` 当前不是 git 仓库（`git status` 在此路径报 “not a git repository”）。不要用 git reset/checkout 等假设；保留现存文件，做实验前备份 binary 或使用不同输出路径。
- 上传日志显示全模型约 **8688 MiB** 常驻。当前模型是混合量化：attention、专家 gate/up 多为 Q4_K；down 是 Q4_K/Q6_K 混合；输出头为 Q6_K。

### 标准验证顺序

```bash
cd /home/hadoop/RX580/m5-sycl
./build_sycl.sh

# Direct runner invocation needs the same backend environment that run_p1p2.sh exports.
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

# Smoke：检查输出的前两个 GEN_IDS 仍为 33,354
M5_WAVE64=1 M5_WAVE64_Q6=1 M5_WAVE64_GU=1 \
M5_WAVE64_GU_SINGLE=1 M5_WAVE64_DOWN=1 M5_WAVE64_RMS=1 \
./m5_sycl \
  --model /home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --tokens '0,19301' --max-new 4 --time

# 必须确认输出里 P1、P2 都是 PASS 且各 48/48；不能只看脚本退出码
M5_WAVE64=1 M5_WAVE64_Q6=1 M5_WAVE64_GU=1 \
M5_WAVE64_GU_SINGLE=1 M5_WAVE64_DOWN=1 M5_WAVE64_RMS=1 \
./run_p1p2.sh 2>&1
```

`run_p1p2.sh` 已改为 fail-closed：runner 非零退出或任意 golden diff 都会令脚本最终返回非零；仍会打印 `P1 exit`/`P2 exit` 和 PASS/FAIL 行。备份在 `/tmp/opencode/run_p1p2.sh.pre_failclosed`。

### 可选路径环境变量

所有实验开关都要求显式设为 `1`；未设置时走 serial 路径。当前源码识别：

| 变量 | 路径 |
|---|---|
| `M5_WAVE64=1` | Q4_K wave64 GEMV |
| `M5_WAVE64_Q6=1` | Q6_K wave64 GEMV |
| `M5_WAVE64_GU=1` | routed MoE grouped Q4_K gate/up |
| `M5_WAVE64_GU_SINGLE=1` | dense/shared gate/up Q4_K wave64 |
| `M5_WAVE64_DOWN=1` | Q4_K 与 Q6_K grouped down wave64 |
| `M5_WAVE64_RMS=1` | RMS sum-of-squares 使用 64-lane double reduction |
| `M5_WAVE64_ROUTER=1` | 大形状 F32 router GEMV wave64 |
| `M5_WAVE64_ATTN_SCORES=1` | attention score wave64；独立开关 |
| `M5_WAVE64_ATTN_OUT=1` | weighted-V attention output wave64；独立开关 |
| `M5_WAVE64_ATTN=1` | 同时打开 scores 与 out；目前不推荐 |
| `M5_WAVE64_MOE=1` | 同时打开 grouped GU 和 down，不适合做单项归因 |
| `M5_DEVICE_SILU=1` | 在 GU kernel 内用 device 精确 exp/div 融合 SwiGLU，跳过 host silu handoff |
| `M5_DEVICE_GATE=1` | 在 attention-out kernel 内融合 sigmoid gate，跳过 host gate handoff |
| `M5_DEVICE_RMS=1` | 单个 fused RMSNorm kernel（64-lane sum + exact sqrt/div + apply） |
| `M5_FUSED_PROJ=1` | Q/K/V/gate 四个投影合并为一个 wave64 kernel |
| `M5_FUSED_ROPEKV=1` | Q/K RoPE 与 K/V fp16 KV cache 写入合并为一个 kernel |
| `M5_FUSED_PROJ_ROPE=1` | 投影 + RoPE + KV fp16 写回全部融合成一个 kernel |
| `M5_FUSED_ATTN=1` | 每层 attention 单 launch：scores + 精确 softmax + V 加权 + gate |
| `M5_FUSED_COMBINE=1` | MoE combine 融进 shared-down GEMV 输出 |
| `M5_FUSED_ROUTER=1` | 单 workgroup router（已验证正确但性能差，不推荐） |
| `M5_FUSED_GU_SHARED=1` | routed + shared gate/up 合并一个 launch |
| `M5_FUSED_DOWN_ALL=1` | routed+shared down 与 combine/residual 合并为一个 kernel（需同时开 GU_SHARED） |
| `M5_WAVE64_SMALL=1` | 把 `sycl_gemv` 的 wave64 最小 `a` 阈值从 1024 降到 256（覆盖 shared-down a=512） |
| `M5_SKIP_KERNEL_WAITS=1` | 省略纯 device kernel 的逐次 wait；runner 自动设 `CLVK_ASYNC_SUBMIT=0`，仅在 D2H/H2D/logits copy 等待（大幅提速） |
| `M5_DEVICE_ROUTER_SELECT=1` | device 端 router 并行 sigmoid + selection（需 device wave64 router；与 host handshake 基本持平） |
| `M5_ROUTER_GRID=1` | wave64 router GEMV + 最后到达组并行 top-k selection 单 kernel（推荐；比 host router 快约 17%） |
| `M5_FUSED_RMS_POST=1` | 把 RMSNorm 融进前一个 o_proj/down kernel 的 last subgroup（门禁通过但略慢，不推荐） |
| `M5_RMS_GROUP=128/256` | fused RMSNorm 的 workgroup 大小（默认 64；256 已通过门禁，skip-wait 下 A/B 优于 64） |
| `M5_WAVE_GROUP=128/256` | wave64 work-group packing（默认 64；实测无收益） |

residual-add 已融合进 attention output projection、dense down projection、MoE combine 的写回路径；这不是 runtime 开关。

## 3. 当前已验证状态

### 推荐的当前基准配置（保持所有正确性门禁）

```text
M5_WAVE64=1
M5_WAVE64_Q6=1
M5_WAVE64_GU=1
M5_WAVE64_GU_SINGLE=1
M5_WAVE64_DOWN=1
M5_WAVE64_RMS=1
M5_WAVE64_ROUTER=1
M5_DEVICE_SILU=1
M5_DEVICE_GATE=1
M5_DEVICE_RMS=1
M5_FUSED_PROJ=1
M5_FUSED_ROPEKV=1
M5_FUSED_PROJ_ROPE=1
M5_FUSED_ATTN=1
M5_FUSED_COMBINE=1
M5_FUSED_GU_SHARED=1
M5_FUSED_DOWN_ALL=1
M5_WAVE64_SMALL=1
M5_RMS_GROUP=256
M5_SKIP_KERNEL_WAITS=1
M5_ROUTER_GRID=1
```

- 已加入 Q4_K wave64 scale/min 解码减少与 lane 展开、Q6 预计算、精确 device 数学融合、投影融合、RoPE+KV 融合、投影+RoPE 全融合、fused attention、fused combine、fused routed+shared GU、fused all-down+combine、wave64 small 阈值、RMS group 256、skip kernel waits（`CLVK_ASYNC_SUBMIT=0`）；P1、P2 均 **48/48 PASS**。
- 最新全融合 + skip-wait + `M5_ROUTER_GRID`（并行 top-k）交替 A/B：P1 decode **7.35 vs 6.24**、P2 **7.47 vs 6.31 tok/s**（约 +17–18%）；完整门禁 P1/P2 各 48/48。
- skip-wait 引入时相对未 skip 的 A/B：P1 约 **6.24–6.75 vs 4.1**、P2 约 **6.31–6.41 vs 4.2**（约 +50–64%）。
- skip-wait 下 5-step `M5_PROF` 中 `handshake_d2h` 等待约 135 ms/token（实际 GPU 计算链），`logits_d2h` 约 11 ms/token，host enqueue 约 20 ms/token；逐步 kernel launch wait 已基本隐藏。
- 当前已验证快照：`m5_sycl.cpp` sha256=`64f198691af5a836a16471ea040582afa36a4819e0f29ad8a1a49ef056731401`，`build_sycl.sh` sha256=`b8103a5d86372657f9018620060709af04ed84ebe369b179ee0b2aff5e9e29ad`；持久备份在 `backups/m5_sycl.cpp.final_gridrouter`、`backups/m5_sycl.final_gridrouter`、`backups/build_sycl.sh.final_gridrouter`（同时保留多份更早的已验证备份）。最新完整门禁 P1/P2 各 48/48，decode 约 **7.35–7.47 tok/s**。
- 最近 profile 热点（5-step）：gu_dot_grouped 290 ms、qkvg_proj（含 proj+rope）约 193 ms、down_grouped（all fused）173 ms、gemv_f32(router) 134 ms、rmsnorm_fused 132 ms、gemv_q4k 102 ms、attn_fused 80 ms、router handshake ~38 ms。
- 4 轮交替 A/B（只含 wave64+RMS 时）：scale 优化 P1 中位数 **2.65 vs 2.37**、P2 **2.72 vs 2.31**。
- 3 轮交替 A/B（两边都有 device math）：`M5_FUSED_PROJ+M5_FUSED_ROPEKV` 后 P1 中位数 **2.92 vs 2.64 tok/s**、P2 **2.88 vs 2.64 tok/s**。
- 3 轮交替 A/B（Q4_K lane 展开前后，均含 router wave64）：P1 中位数 **3.30 vs 3.19**、P2 **3.33 vs 3.18 tok/s**。
- 3 轮交替 A/B（`M5_FUSED_DOWN_ALL` 前后）：P1 中位数 **4.00 vs 3.55**、P2 **4.06 vs 3.58 tok/s**（约 +13%）。
- `M5_FUSED_PROJ_ROPE` 通过双门禁；3 轮交替 A/B P1 中位数 **4.14 vs 3.98**、P2 **4.17 vs 4.04 tok/s**；profile 中投影+RoPE+KV 从约 243 ms/5-step 合到约 193 ms。
- 试过 `q4k_wave64_lane_dot2`（两列共享 x 加载）：gu_dot_grouped 仅约 289 vs 293 ms，qkvg 持平、step_wall 略高，已撤回。
- 单次 GPU 频率波动很大；最终汇报用多轮交替中位数，不用某一次峰值（曾出现 P1 4.12/4.43）。
- **未纳入推荐**：`M5_WAVE_GROUP=128` 与 64 持平略低（3 轮 A/B P1 2.79 vs 2.81、P2 2.80 vs 2.82）；`M5_FUSED_ROUTER=1` 通过 P1/P2 但单 workgroup router 导致 decode 从 3.04 掉到 2.55 tok/s。
- `M5_WAVE64_ROUTER=1` 在全融合配置上通过 P1/P2，profile 中 `gemv_f32` 约 1.0 ms/call（serial 约 1.55 ms/call）；仍建议做最终交替 A/B 再定默认取舍。
- `M5_FUSED_ATTN`（2.93/2.92）、`M5_FUSED_COMBINE`（3.04/3.04）、`M5_RMS_GROUP=256`（3.39/3.55）、`M5_FUSED_GU_SHARED` 都已分别通过完整门禁；最终仍建议再做一次整体无 profile 交替 A/B 固化总增益。
- 同日 P4 CUDA 参考 P1/P2 decode 约 18.22/18.35 tok/s；RX 580 当前仍约慢 6×左右。这两个 runner 的不同实现路径只作量级参考。
- 这些路径通过 runtime opt-in 启用；serial 路径仍是源码默认。不要未经 P1/P2 和性能复测就把实验路径改成默认。

### 已验证但当前不推荐叠加

| 变体（在上面的基准配置上叠加） | P1/P2 正确性 | decode 观测 | 结论 |
|---|---|---:|---|
| `M5_WAVE64_ATTN=1`（scores+out） | 两者均 48/48 | 2.33/2.34 tok/s | 慢于 RMS 基准；不推荐 |
| `M5_WAVE64_ATTN_SCORES=1`（仅 scores） | 两者均 48/48 | 2.37/2.33 tok/s | 仍未胜出；保留为实验开关 |
| `M5_WAVE64_ROUTER=1` | 两者均 48/48 | 2.62/2.48 tok/s | 接近但未稳定超过 RMS 基准；保留 opt-in，不纳入推荐组合 |

Router profile 曾显示 `gemv_f32` 从约 344 ms 降到 212 ms/8-token，但无 profile 的 P1/P2 没有一致端到端增益。这是“微基准或单项 profile 变快，不代表整体变快”的实例。

### 已完成的有效优化

- Q4_K/Q6_K block-dequant hoist：保留与 oracle 相同的每输出累加顺序；独立 bitwise 测试及 P1/P2 通过。
- Q4_K wave64 每 lane 只解码实际使用的 4 组 scale/min（GEMV、GU、down、shared 共用 helper）：已 build、smoke `[33,354]`、P1/P2 双 48/48；4 轮交替 A/B 中位数 P1 2.65 vs 2.37、P2 2.72 vs 2.31 tok/s，已作为推荐配置的一部分保留。
- Q4/Q6 wave64 GEMV、MoE grouped GU、shared/dense GU、Q4/Q6 grouped down：都曾组合通过 P1/P2。
- residual add 融入相邻输出：P1/P2 通过，消除了独立 residual kernel launch。
- 精确 device 除法/平方根：`math_probe6.cpp` 对 1M 随机输入验证 `exact_div`、`exact_sqrt`、`1/sqrt` 以及由 `m5_expf.hpp`+`exact_div` 组成的 silu/sigmoid 均为 **0 mismatch**。注意 device 原生 `sqrt(double)`/`sqrtf` 在大范围输入上不可靠，改用整数 bit-exact sqrt + 精确中点校正。
- `M5_DEVICE_SILU`、`M5_DEVICE_GATE`、`M5_DEVICE_RMS`：已组合通过 P1/P2；5-step profile 中 handshake 从约 236 ms 降到约 88 ms（总），RMS 两 kernel 约 187 ms 降为 fused 约 138 ms（同一轮噪声下）；但精确数学让 GU/attn_out 略增，整体为净收益。
- `M5_FUSED_PROJ`：Q/K/V/gate 四投影合一个 launch；`M5_FUSED_ROPEKV`：Q/K RoPE + K/V fp16 cache 写入合一个 launch。组合后 3 轮交替 A/B 稳定快约 9–11%，P1/P2 各 48/48。
- attention score handoff 已从复制整段 context 缓冲改为仅传输当前步有效的 `n_head × (pos+1)` 区域。
- 成对 D2H/H2D copy 改为同一 in-order queue 提交后等待最后一个 event；P1/P2 通过。此前 profile 中 handshake 改善有限，避免重复做同类小优化而不测端到端。

### 已排除或需谨慎的方向

- `M5_WAVE64_ATTN_OUT` 路径 profile 的 `attn_out` 明显变慢；整个 attention wave64 的 P1/P2 decode 也偏慢。
- 只开 Q4 down wave64 曾较慢；Q4 与 Q6 混合 down 都覆盖后才在完整组合中通过且有改善。down 测试必须覆盖模型真实混合量化层。
- cooperative partial / 改变串行 dot 累加顺序曾更慢或有数值偏差；不要把它无门控地带回。
- 以前整体移除每 kernel 的 `wait_and_throw()` 后 smoke token 错误，已撤销。不能简单删 wait；先找出失败原因并做最小队列依赖探针。
- 新建 CPU worker threads 并行 host `expf` 的 16K 元素探针比单线程慢；当前不建议走线程池/逐调用创建线程路线。
- host-USM / 普通 malloc 的往返探针只见小幅、尺寸相关变化；尚无证据说明它能稳定改善完整 decode。

## 4. Q4_K scale 解码候选（已完成验证并保留）

在 `m5_sycl.cpp` 的两个 Q4_K wave64 解码环节中，把每 lane 每 block 解码 8 组 scale/min 的数组，改成只计算当前 lane 实际会用到的 4 组：

- `q4k_wave64_gemv`
- 通用 helper `q4k_wave64_lane_dot`（被 GU、down、shared 路径复用）

验证记录（2026-12-24）：
- 旧 binary 备份：`/tmp/opencode/m5_sycl_pre_q4_scale_candidate`。
- Smoke `[33,354]` 通过；P1/P2 各 48/48 PASS。
- 两轮初步 A/B 后，又做了 4 轮交替顺序 A/B（OLD/NEW 顺序每轮互换）：NEW 每一轮都更快；P1 中位数 2.65 vs 2.37 tok/s，P2 中位数 2.72 vs 2.31 tok/s。单次仍有明显 GPU 频率波动，因此保留区间表达，不声称精确倍数。
- 结论：保留为推荐配置的一部分。下一步实验不要再把它当作未验证源码改动。

## 5. 有优先级的优化路线

每次只改变一个主要变量。先验证单项，再逐项叠加；避免一次开多个新 wave64/融合路径后无法归因。

### P0：测量和门禁先变可靠

#### P0.1 profiler 覆盖与 fail-closed 门禁（已完成基础版）

2026-12-24 已修改 `m5_sycl.cpp` 与 `run_p1p2.sh`：

- 每个实际 launcher 都恰好一次 `prof_acc()`；补齐 `embed`、`rmsnorm_sum/apply`、`kv_write`、`combine`。
- `handshake` 拆成 `handshake_d2h`、`handshake_host`、`handshake_h2d`；`logits_d2h` 独立计时。
- 新增 `step_wall` 与 `PROFILED` 行，前者是整步 wall，后者是各类别相加；unattributed 应接近 0。
- `prof_now()` 在未开 `M5_PROF` 时立即返回 0，避免默认路径做多余时钟读取。
- `run_p1p2.sh` 对 runner 非零退出或 golden diff 返回非零。

5-step smoke profile 已验证：`PROFILED 1965.9 ms` 对 `step_wall 1967.0 ms`，unattributed 1.1 ms，说明分区基本覆盖整步。后续可继续把 `rmsnorm_bitexact` 的 host math 独立拆出更细 label，但不是当前瓶颈定位的前置条件。

#### P0.2 控制 A/B 噪声

- 不同时运行多个 GPU gate/profile/benchmark。
- 固定模型、prompt、生成 token 数、cache 目录和 runtime 环境；交替运行 A/B，丢弃首次 shader/cache 冷启动样本。
- 性能筛选可用 P1/P2 各 8–16 token，多次交替取中位数；候选胜出后必须跑完整 48-token P1/P2 gate。
- 推荐保留标准：P1、P2 都正确；未 profile 的中位数两者都不退化，期望至少有约 3–5% 可重复提升才并入推荐配置。低于噪声的改善留作实验或不保留。
- 每条结果记录完整环境变量、prompt、max-new、wall throughput、是否 `M5_PROF`、binary/source 状态和是否首次编译。

### P1：低/中风险，优先验证

#### P1.1 Q4_K wave64 scale/min 解码减少（当前待测）

见第 4 节。只计算 lane 实际需要的 4 组 scale/min。先正确性，再性能。编译器可能已经做了等价优化，所以必须看实测，不以源代码操作数减少推断性能。

#### P1.2 多个 wave64 subgroup 打包到一个 work-group（已实现待完整验收）

当前源码已加入 `M5_WAVE_GROUP=128/256`（默认 64）：把所有 wave64 kernel 的 local size 改为可配，lane 用 `global_id & 63`，输出 id 用 `global_id >> 6`，并给 padding 输出加越界 guard。64/128/256 的 smoke 均保持 `[33,354]`；128 的完整 P1/P2 与性能 A/B 见后续记录。

约束：

- lane 编号必须取 subgroup-local id（或保证为 global id 的低 6 位），不能继续误用 0..127/255 的 work-group local id。
- 输出 id 仍按完整 subgroup 计算；每个 subgroup 内的 lane work 和 reduce 顺序必须不变。
- 对 `nout` 做 padding/越界保护；只让有效输出写回。
- 从 Q4 GEMV 单项开始，依次试 2-wave、4-wave；再分别扩到 Q6、GU、down。每项单独 profile + P1/P2。

这是很适合先于改变浮点 reduction 算法的实验：目标是改变 work-group packing，而不是改变每 subgroup 的数学。

#### P1.3 subgroup-uniform dequant 参数共享

Q4/Q6 wave64 每 lane 会重复读/转换 block-uniform 的 half `d`（Q4 还有 `dmin`），Q4 scale/min 也是每个输出 subgroup共享的。试 subgroup broadcast：单 lane 解码 uniform 参数，再广播给该 subgroup；先只做 `d`/`dmin`，再考虑 scale/min。

- 不要一次引入大量 shuffle；记录 SPIR-V/RADV 生成效果或单项 kernel profile。
- Q4 scales 的 p 值有 lane parity 关系；广播源 lane必须按 subgroup lane 布局正确选择。
- 通过 P1/P2 且 profile 和端到端都改善才保留。若 subgroup broadcast 编译或 runtime 支持差，撤回该实验，不扩成复杂 scratch/shared-memory 路径。

#### P1.4 合并 Q 与 K 的 RoPE launcher

目前每层 Q、K 分别调用 `sycl_rope`；它们使用相同 pos、head_dim、cos/sin 表和独立输出。写 `sycl_rope_qk(q,k,n_head,n_head_kv,...)`，一个 range 覆盖两组 head，保持每个 pair 完全相同的读值与四则表达式顺序。

- 先只融合这两个独立 RoPE kernel，不连带改投影。
- P1/P2 门禁后验证 `rope` launcher 次数约减半、端到端是否变化。

#### P1.5 V projection 直接写入 fp16 KV cache

当前 V GEMV 写 `d_vcur`，再由 `sycl_kv_write` 转成 fp16 并写 cache。候选是让 V GEMV 保持相同累加结果，直接做现有 `f32_to_f16` 并写 `d_kv_v + offset`，消掉临时向量和单独 V copy/conversion kernel。

- 确认 f32 GEMV 输出位置、cache offset 和 f16 round-to-nearest-even 与 oracle 完全一致。
- K 路径暂不一起融合，因为还要 RoPE pair 运算；先独立做 V。

### P2：高收益，但需要精确数学证明

#### P2.1 将 bit-exact SwiGLU 从 host 移回 device（已完成 opt-in 版本）

`math_probe6.cpp` 已证明：`exact_div` + `exact_sqrt` + `m5_expf.hpp` 在 1M 随机输入上对 glibc 均 0 mismatch；`M5_DEVICE_SILU=1` 已把 SwiGLU 融进 routed grouped GU 与 shared/dense GU 的输出写出，通过 P1/P2。`M5_DEVICE_GATE=1` 也把 attention sigmoid gate 融进 `attn_out`；`M5_DEVICE_RMS=1` 是 fused RMSNorm。

仍需后续推进的数学路径：

1. Attention softmax 目前仍做 host D2H/host softmax/H2D（`softmax_bitexact`）；可用 `m5_expf`+`exact_div` 写 device softmax（每 head 保持 `v=r*scale`、max、expf、double sum、inv、multiply 顺序），再考虑是否与 attn kernel 融合。
2. Router 的 sigmoid/top-k/normalize 仍在 host（离散 selection，1 ULP 会翻转 expert）；若要迁回 device，需逐字保持严格 `>` top-k、bias 仅用于 selection、unbiased probs gather、double sum、2^-14 clamp、scale，并先做独立 router kernel + P1/P2。
3. 对极端/次正规/Inf/NaN 输入补更全面 probe；目前模型输入区间验证通过，但不要把“实际输入通过”写成所有 IEEE 特殊值都精确。

#### P2.2 精确 RMSNorm 融合

当前 RMSNorm 是 sum kernel → mean D2H → host glibc sqrt/div → apply kernel。`M5_WAVE64_RMS` 的双门禁已过，但 double reduction 顺序与 serial oracle 不同，token gate 通过不表示 mean bitwise 相同。

目标是在一个 work-group 内 sum/reduce、求与 oracle 一致的 scale、再应用 `y=(x*scale)*w`，避免每个 RMSNorm 的 host round-trip 和第二次 launch。前提是实现并 probe exact float sqrt/div；保留 CPU oracle 顺序测试。

试验应逐层分解：

- 先验证 exact sqrt/div helper；
- 再比较 serial-double mean 与当前 wave64 mean 的 bit pattern；
- 先独立 fused RMS kernel opt-in；
- 如果只在 token gate 通过但 RMS mean 有偏差，记为“token-equivalent candidate”，继续长序列 P1/P2/P3 或不采用；不能写成 bitwise-exact。

#### P2.3 Attention gate、softmax 和 router 分阶段移回 device

- Attention gate：在 weighted-V 输出后或其写出时按 oracle 逐元素顺序应用 exact sigmoid，目标是取消两次 D2H/一次 H2D。
- Softmax：device 按每个 head 保持 `v=r*scale`、max、glibc expf、double serial sum、float inverse、`p=e*inv` 的具体顺序。每 head 单 work-item 会保持顺序但并行度低；任何并行 sum 都需单独验证。
- Router：先保留精确 logits，之后把 sigmoid、bias、严格 `>` top-k、unbiased probs gather、double sum、2^-14 clamp、normalize、scale 逐字迁移。top-k tie 行为与 selection index 顺序必须一致。可采用“wave64 logits + 第二 kernel 单 work-item routing”先消 host handoff，不必一次融合。

建议顺序：attention gate/softmax（非离散 selection）→ router 最后。每一段先比较中间 buffer bitwise，再跑双 golden gate。

### P3：同步和 launch 粒度（已解决根因并采用 skip-wait）

`async_probe.cpp` 已证明：clvk patch 默认 `CLVK_ASYNC_SUBMIT=1` 时，省略中间 kernel wait 会产生大量 mismatch；但设置 **`CLVK_ASYNC_SUBMIT=0`** 后，kernel→kernel 与 host-synced chain 均为 0 mismatch。runner 的 `M5_SKIP_KERNEL_WAITS=1` 会在创建队列前自动 `setenv("CLVK_ASYNC_SUBMIT","0",1)`，并将所有 `g_q->parallel_for(...)` 改为可选等待（`M5_PAR_WAIT`）：纯 device kernel 之间不等待，D2H/H2D memcpy 与最终 logits copy 仍等待。

- 完整 P1/P2 48/48 通过；交替 A/B 提升约 50–64%（P1 约 6.24–6.75、P2 约 6.31–6.41 tok/s）。
- 不要把 `M5_PROF` 的逐 kernel 时间当作 skip-wait 下的 GPU kernel 时间：此时它们只是 host enqueue 时间；`step_wall` 和外部 TIMING 才是总时间。
- 保留 D2H/H2D 等待是正确性要求；不要同时使用 `CLVK_ASYNC_SUBMIT=1`。

### P4：较长期/探索性

- Q/K/V/gate projection 合并成 multi-output GEMV：输入 norm 向量相同，可减少每层多个 launch；要支持 Q4/Q6 混合、输出维数差异，避免统一 scratch 转换，逐项保留每列累加数学。
- K projection + RoPE + KV 写回融合：潜在少两个临时操作/launch，但 pair RoPE 需要配对生成 K 两维，可能重复 dot；先用 profile 的 Q/K/V 单项时间判断是否值得。
- MoE/GU/down 内存布局：wave64 lane 当前按列内部 packed Q4/Q6 数据访问；用真实 profile/地址分析决定是否做模型加载时 repack。模型权重常驻约 8.7 GiB，不要不经显存余量核算就复制整份权重。
- 对 Q6_K 做 lane decode 优化、group packing，优先覆盖输出头与 mixed down；不要仅用独立小矩阵 microbenchmark 评价。
- 如果完整 profile 证明输出头 Q6 GEMV 是热区，再比较多列/多输出组合和 row/column layout；当前 Q4/Q6 wave64 已是明显加速路径。
- command graph、out-of-order queue、FP fast-math、native exp/div：目前风险高或已有已知失败，不列为近期候选。

## 5.1 最新全融合 profile（5-step, proj-rope + down-all + GU-shared 融合，约 248 ms/step）

- `gu_dot_grouped`（含 routed+shared）约 293 ms/5-step（59 ms/step）
- `qkvg_proj`（含投影+RoPE+KV 写回）约 193 ms/5-step（39 ms/step）
- `down_grouped`（routed+shared down+combine）约 175 ms/5-step（35 ms/step）
- `gemv_f32`（router wave64）约 134 ms/5-step（27 ms/step）
- `rmsnorm_fused` 约 132 ms/5-step（26 ms/step，57 calls/step）
- `gemv_q4k`（o_proj，28 calls/step）约 102 ms/5-step（20 ms/step）
- `gemv_q6k` 约 44 ms/5-step（2 calls/step：dense/output head）
- `attn_fused` 约 80 ms、`gu_dot` 仅 dense 层约 10 ms
- router host handoff 仍在：`handshake_*` 合计约 38 ms/5-step（7.6 ms/step）；`M5_FUSED_ROUTER` 反而慢，原因是单 workgroup router GEMV。

剩余优先方向：`gu_dot_grouped`/`qkvg_proj` 的 Q4/Q6 lane 计算优化、router 无单 workgroup 瓶颈的 device 方案（或保持 host handshake）、以及进一步的安全 launch 合并；P3 去 wait 已被 probe 排除。

已测试并撤回：Q4 block 两两展开（`q4k_wave64_lane_block`）profile 略慢（1498 vs 1467 ms/5-step）；Q4 8-subblock×4-weight chunk lane 映射两种版本均慢（普通版 1295 vs 1239；无分支+float4 版 decode 6.04/6.11 vs 6.25/6.32）；`select_from_group` Q4 scale broadcast 略慢（1263 vs 1251 ms/5-step）；`q4k_wave64_lane_dot2` 双列复用无收益；`M5_WAVE_GROUP=128` 无收益；`M5_FUSED_ROUTER=1` 数值正确但显著变慢；`M5_FUSED_RMS_POST=1` 门禁通过但 6.16/6.22 低于不融合的 6.27/6.34；`M5_DEVICE_ROUTER_SELECT=1` 门禁通过但与 host router 基本持平（opt-in）；`M5_ROUTER_GRID=1` 在串行 top-k 时与 host 持平，改成 64-lane 并行 top-k 后提升到 7.35/7.47 并已纳入推荐；显式 `sycl::fma` 改写 Q4/Q6 点积虽 P1/P2 仍 48/48 但性能降到 6.06/6.15（已撤回）；router 4 累加器展开门禁通过但 6.29/6.35 与基线 6.29/6.30 持平，风险不划算已撤回；`M5_FLUSH_LAYERS=1`（每层 `clFlush` 不等待）门禁通过但 7.00/7.09，低于不 flush 的 7.35/7.47（已撤回）；Q4_K block 扩成 208B 加预解码 `float ds[8]/mm[8]` 元数据虽 bitwise 一致且门禁 48/48，但 decode 7.15/7.23 略慢于 7.35/7.47（已撤回）；`M5_WAVE_GROUP=128` 在最终配置下与 64 基本持平/略好但差异在噪声内，默认仍 64；`async_probe` 默认 `CLVK_ASYNC_SUBMIT=1` 去 wait 错误，`CLVK_ASYNC_SUBMIT=0` 后正确并已用于 skip-wait 推荐配置。

## 6. 当前 profile 应如何解读

最近 RMS 基准与 router 变体的 `M5_PROF=1 --max-new 8` 数据：

| 类别 | RMS 基准 | 加 router wave64 | 备注 |
|---|---:|---:|---|
| gemv_f32 | 343.6 ms | 211.9 ms | router kernel 有明显局部改善 |
| gemv_q4k | 755.6 ms | 748.5 ms | |
| gemv_q6k | 260.1 ms | 258.5 ms | |
| rope | 158.4 ms | 157.5 ms | 当前 q/k 两次 launcher |
| attn_scores / attn_out | 107.2 / 72.0 ms | 106.1 / 69.3 ms | attention wave64 不作为当前推荐 |
| gu_dot / grouped | 230.8 / 456.2 ms | 227.6 / 452.6 ms | |
| down_grouped | 398.4 ms | 396.5 ms | mixed Q4/Q6 down 都启用 |
| handshake | 778.0 ms | 762.6 ms | 含 host-assist 操作整体，不是纯 copy |
| 汇总 | 3560.3 ms | 3391.1 ms | 只累计有 `prof_acc` 的类别，不是全 runner wall |

另一次仅 attention scores wave64 的 profile `attn_scores=90 ms`，但 profile 汇总为 3744 ms；该次其他类别也有波动，不能推出 scores wave64 让端到端变慢多少。完整无 profile P1/P2 测量显示 scores-only 组合 decode 2.37/2.33 tok/s，故目前不推荐。

源码审计发现 profile 标签表中有若干名称从未调用 `prof_acc`，包括 embed、RMS 内部 kernels、kv_write、combine 等。优先修复这点，随后重新做 profile 才能可靠排序。

## 7. 建议执行顺序（给下一位模型的 checklist）

1. **先完成当前 Q4 scale candidate**：备份旧 binary → build → smoke → P1/P2 → unprofiled A/B。
2. **修好 fail-closed 门禁和完整 profiler**，保存一份可重复 baseline 结果。
3. **试 2/4 wave per work-group packing**，先 Q4 GEMV，再 GU/down/Q6；不改 subgroup 内 reduction。
4. **试 Q/K RoPE fuse**，这是低数值风险、容易归因的 launch 合并。
5. **试 subgroup broadcast dequant scalar**（先 d/dmin），与 work-group packing 分开测试。
6. **试 V GEMV 直接 fp16 cache 写回**。
7. 再投入精确 float division/sqrt probe；若通过，先做 SiLU device opt-in，再做 RMS/gate/softmax，router 最后。
8. queue wait 仅在明确定位此前 async smoke 错误之后重试。
9. 每合入一项都更新本文件的状态表；失败也记录“测试过/为什么撤回”，避免下一会话重复花时间。

## 8. 结果记录模板

每项实验追加以下内容（可以追加到本文件，也可把详细 log 放 `/tmp/opencode/` 并在此引用）：

```text
日期/候选：
源码文件及改动：
Binary（baseline/candidate）：
完整 M5_* 环境：
构建结果：
Smoke 锚点：
P1 oracle：PASS/FAIL，decode tok/s
P2 oracle：PASS/FAIL，decode tok/s
无 profile A/B：P1 中位数、P2 中位数、重复次数、顺序
M5_PROF：仅作为局部定位，附日志路径
结论：保留为推荐 / 保留 opt-in / 撤回
下一步：
```

## 9. 相关文件

- 本计划：`/home/hadoop/RX580/m5-sycl/OPTIMIZATION-PLAN.md`
- 历史移植/基准记录：`/home/hadoop/RX580/PORT-NOTES.md`（第 38–40 步）
- SYCL runner：`m5-sycl/m5_sycl.cpp`
- 构建：`m5-sycl/build_sycl.sh`
- P1/P2 门禁：`m5-sycl/run_p1p2.sh`
- 已验证 glibc expf device helper：`m5-sycl/m5_expf.hpp`（当前 runner 未调用）
- 较早探针：`m5-sycl/math_probe*.cpp`、`risk_dequant.cpp`、`risk_pipeline.cpp`、`coop_probe.cpp`
- 最近 profile logs（若 `/tmp` 尚在）：`/tmp/opencode/wave_rms_prof.err`、`wave_router_prof.err`、`wave_attn_prof.err`、`wave_attn_scores_prof.err`

## 10. 2026-12-25 优化记录与当前最佳配置（重要）

### 10.1 当前推荐验证配置（P1/P2 各 48/48，decode 13.91/14.03 tok/s）

```bash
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
# 不要设置 M5_FUSED_PROJ_ROPE：它优先于 split/rope-in-attn 路径且更慢
# 可选：M5_SEP_GATE=1（独立 attention gate kernel，A/B 基本持平，不推荐）
```

注意：`M5_WAVE64_ROUTER` 仍保留在推荐集（虽然 `M5_ROUTER_GRID` 实际接管 router 路径；它只在非 grid 大形状 F32 GEMV 使用）。`CLVK_SMALL_GTT_MB=0` 由 `m5_sycl_load` 自动 `setenv`（若用户已显式设置则尊重用户值），不需要手写进命令。

### 10.2 已合入并验证的重大优化（按时间顺序）

1. **clvk 小缓冲 GTT 问题（最大单项收益，+35%）**
   - 根因：clvk 补丁默认把 `<2 MiB` 的普通 `clCreateBuffer` 放到 host-visible GTT。m5 runner 的 router 权重（每层 1.25 MiB）、shared-expert 权重、KV cache、激活/scratch 都 `<2 MiB`，全部经 PCIe 访问；只读/计算微基准被严重污染。
   - 修复：`m5_sycl_load` 在创建 queue 前 `if (!getenv("CLVK_SMALL_GTT_MB")) setenv("CLVK_SMALL_GTT_MB", "0", 1);`，让所有非 host-flag buffer 进 VRAM。全部模型仍可常驻（8688 MiB weights + 约 30 MiB KV/激活）。
   - 结果：P1/P2 从 7.53/7.86 → **10.15/10.35**，48/48 不变。恢复环境时务必确认 `/home/hadoop/RX580/persist/clvk-src/src/device.hpp` 的 `CLVK_SMALL_GTT_MB` 钩子仍在。

2. **无分支精确 fp16 → fp32 转换**
   - 原分支版 `f16_to_f32` 在 Q4/Q6/attention 热区占比很大；改成对全部 65536 个位型逐位一致的无分支 select 实现（host 全量验证 0 mismatch），attention KV 用精确版，Q4/Q6 静态 header 用去掉 inf/nan 分支的 `f16_to_f32_hdr`（模型扫描确认所有 Q4/Q6 block header 无 inf/nan，但有大量 subnormal，不能省 subnormal 路径）。
   - A/B：P1/P2 7.53/7.64 vs 7.37/7.47（稳定小胜，保留）。

3. **Permuted-input Q4_K wave64 + factorized dot（10.35 → 约 12.9）**
   - 新 lane 映射：64 lane 中每 8 lane 负责一个 32-weight sub-block 的 4 连续权重，lane 共享同一组 scale/min；3 个 uniform 32-bit scale 解码 + 1 次 32-bit 权重加载 + 4 个 coalesced x 加载。
   - Producer（`rmsnorm_fused`、`attn_fused`、`gu_moe_fused`）在写回时顺手写 permuted 副本，`m5_perm_idx(i)` 在每个 256 块内把 `[sb:3][c:3][k:2]` 排成 `[k:2][sb:3][c:3]`；无额外 xperm kernel。
   - 代数：`Σ_w (ds*q - mm)*x` 改为每个 block `ds*Σ(q*x) - mm*Σx`（`sx` 内联 `(x0+x1)+(x2+x3)`，无需 xsum buffer），`ad/am` 独立累加 + pairwise `sq`（`tree2acc`）。这改变了求和舍入；非 factorized 的全开 perm 在 P2 token36 翻了（`16693:16.6393604 vs 8987:16.6379375` margin 1.4e-3，perm 结果 8987 领先 5.5e-4），factorized 后全开 mask15 重新通过 P1/P2 48/48。
   - `M5_PERM_X=1` 默认 `perm_mask=15`（4 个 op 全开：qkvg=1, gu=2, oproj=4, down=8）；`M5_PERM_MASK` 可逐项关掉做实验。此前非 factorized 时 mask15 挂 P2、其余 1..14 都过；factorized 后 mask15 也过且最快。
   - 微基准：factorized tree2acc 在 gu shape 27 层总计 15.97–16.58 ms，对比原 exact 24–25 ms。
   - 注意：perm helper 的 header 用 `f16_to_f32_hdr`，依赖模型 Q4/Q6 header 无 inf/nan；若换模型需重扫或改回精确版。

4. **QKVG 单列 wave + RoPE 融入 attention（12.9 → 约 12.95/13.82）**
   - A/B 发现现在 `M5_FUSED_PROJ_ROPE`（Q/K 成对串行）慢于 `M5_FUSED_PROJ` 的单列 `qkvg_fused` + 独立 RoPE：P1 12.71 vs 12.56，P2 12.90 vs 12.74。因此推荐配置**不再设置** `M5_FUSED_PROJ_ROPE`。
   - `M5_ROPE_IN_ATTN=1`：`qkvg_fused` 中 K 只在 128 个 pair unit 上成对计算并直接写 f16-rounded K cache，V 单列直接写 cache；Q 在 `attn_fused` 开头由 lane 原地旋转；彻底去掉每层 `rope_kv` kernel 和 `d_kcur/d_vcur` 往返。
   - 配套把 KV cache 改成 fp32 存储 f16-roundtrip 值（`f16_to_f32(f32_to_f16(x))`），attention 读写直接 float，省掉每次读 KV 的转换；并行 softmax（全 lane 计算 exp，lane0 保持严格 t 顺序 double 求和，subgroup broadcast inv）；数值与 oracle 逐位一致。

5. **独立并行 device SwiGLU（12.95 → 13.82）**
   - 根因：inline `M5_DEVICE_SILU` 每个输出 wave 只有 lane0 执行 `m5_swiglu_exact`（8704 个输出 × 27 层），64 lane 利用率 1/64 且 `m5_exact_div` 的 FP64 循环放大了成本。
   - `M5_SEP_SILU=1`：GU kernel 只写原始 gate/up（`FUSE_SILU` 模板编译期移除内联数学），随后 `sycl_silu_device` 以 `8704 threads/layer` 满 lane 并行算 `m5_swiglu_exact`，并同时写 normal + permuted 激活（供 down permuted Q4 使用）。
   - 结果：P1 13.63 / P2 13.82（各 48/48）；短测一度 18.5 tok/s（仅作 smoke 观察，不作稳定指标）。

6. **Attention 128-thread workgroup（13.82 → 14.03）**
   - `M5_ATTN128=1`：`sycl_attn_fused<APPLY_GATE, LSZ=128>`，一个 head 用 128 threads（2 个 subgroup），score/softmax exp 更多并发，V 阶段每 lane 只算 1 个 dim；max/ inv 通过 `r.d_downs` 暂存 + `group_barrier` 在 2 个 subgroup 间同步（double 求和仍 lane0 按 t 顺序，保证 bitwise），Q rotation 也并行到 64 pairs。
   - 3 轮 A/B：P1 13.91 vs 13.75，P2 14.04 vs 13.95；完整门禁 P1/P2 各 48/48，最终 13.91/14.03。

7. **其他安全微优化**
   - Router grid GEMV u8 展开（不改变 lane 内累加顺序，bitwise 相同）。
   - 旧 Q4 helper（非 permuted fallback）用 3 次 32-bit uniform scale 加载 + `f16_to_f32_hdr`（bitwise 等价解码）；当前 mask15 热路径主要用 permuted helper，但 fallback/关闭 perm 时仍受益。
   - GU `FUSE_SILU` / `PERM`、qkvg `PERM/ROPE_IN`、q4k_gemv `PERM`、down_moe `PERM_ACT` 模板化，编译期去掉未选中路径，降低 register/icache 压力（P2 A/B 13.90 vs 13.86）。
   - `m5_sycl_load` 打印/分配新 perm buffers：`d_h_perm`、`d_h2_perm`、`d_attn_perm`、`d_au_perm`（均在 VRAM；m5_sycl.hpp 中声明，free 中释放）。

### 10.3 本轮测试后撤回/未采用

- **非 factorized permuted Q4 全开**：P2 token36 翻转（见上）；factorized 后才保留全开 mask15。
- **Q4_K block 扩成 208B 预解码 metadata**：bitwise 一致但 decode 7.15/7.23 < 7.35/7.47（额外 44% 流量）；后续各种 `predec4/predec_scalar` probe 也比当前 perm helper 慢。
- **新 Q4 lane 映射**：8-out/wave、4-out/wave、2-out/wave 均慢于旧/当前映射；`sub_nf`/`sub_f_vec`（不 perm 原 x + float4）因 stride/float4 慢（34–46 ms/27layers vs 16 ms）；w32 factorized 17.9 vs 16.1；`subp_nf_bl_d`（double 累加）28 ms（FP64 1/16 吞吐）。
- **`subp_f_bl` 预计算 xsum buffer** 比内联 `sx` 慢（17.7 vs 16.5），已弃。
- **Q6 新 lane 映射**（subblock 共享 scale + float4 x/word load）：9.3–12.5 ms vs 当前 5.4 ms；弃。
- **Q6 header 改回 branchy clz**：单独 probe 略快，但合入 down kernel 后整机 A/B 变慢约 1.6%（与 tree2acc 混合测试 `tree2acc_q6branch` 12.46/12.61 vs OLD 12.70/12.88），撤回；当前 Q6 使用 `f16_to_f32_hdr` 无分支版。
- **`tree2acc + q6branch` 组合** A/B 明显慢于 fact_perm15，已撤回该组合；随后基于 fact_perm15 重新单独合入 `tree2acc`（ropein 阶段通过门禁 12.80/12.95）。
- **`M5_SEP_GATE=1`**：A/B P1 13.63 vs 13.64，P2 13.83 vs 13.86（略慢/持平），保留为 opt-in 不推荐。
- **`M5_WAVE_GROUP=128/256`**：当前最终栈 screen WG64 12.79 vs128/256 12.77（P1），无收益；默认 64。
- **`M5_RMS_GROUP=64/128`**：screen P1 12.50/12.68 vs256 12.80，保持 256。
- 旧记录中的 `M5_FUSED_RMS_POST`（略慢）、`M5_FLUSH_LAYERS`（慢）、Q4 metadata 208B、显式 FMA、router 4 累加器等仍保持撤回。

### 10.4 环境/模型恢复注意（重要）

- 2026-12-25 工作开始时 `/home/hadoop/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` 已不存在（该目录只剩 `MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`；Q3_gud 的 packed Q3_K 专家布局当前 runner 不支持）。已重新下载同哈希副本，并按用户要求放到 `/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`：
  - sha256 `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`
  - 大小 9,115,883,936 B
  - 来源（约 10 MB/s，约 16 分钟）：`https://modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/master/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`
- `run_p1p2.sh` 已支持 `M5_MODEL=...` 覆盖默认模型路径，当前默认指向 `/home/hadoop/RX580/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`；本会话门禁已全过。
- `/tmp` 是 tmpfs；若重启后 Q4 模型/`clvk`/golden 丢失，按第 2 节重建 clvk，并重新下载 Q4（或用 `oracle_top5.cpp` 重生成 golden）。
- 当前持久快照：
  - `backups/m5_sycl.cpp.attn128` === 当前 `m5_sycl.cpp`，sha256 `81079b8bf10302bae353a732b3e0e55da1ab204d2a5508e030ee21403482eea2`
  - `backups/m5_sycl.attn128` === 当前 `m5_sycl`
  - `backups/m5_sycl.hpp.attn128`、`backups/run_p1p2.sh.attn128_m5model`
  - 早期已验证备份仍保留（`final_gridrouter`、`branchless_f16`、`fact_perm15`、`sepsilu`、`perm_tmpl` 等）。

### 10.5 剩余热点与后续建议

当前最终 profile（skip-wait 下 `logits_d2h` 等待约 63 ms/step，host enqueue 总计约 13 ms 被隐藏）显示 GPU 时间仍主要集中在：
1. `gu_dot_grouped`（约 20–25 ms/step，仍最大）
2. `qkvg_proj`（约 12–14 ms/step）
3. `down_grouped`（约 12–14 ms/step）
4. `gemv_q6k` 输出头+dense down（约 6–7 ms/step）
5. `gemv_q4k` o_proj（约 5–6 ms/step）
6. `attn_fused`（约 3–4 ms/step）、`router_fused`（约 2.5–3 ms/step）、`rmsnorm_fused`（约 2 ms/step）、`silu_device` GPU 约 0.5 ms/step。

可继续尝试但未验证的方向：
- Q6 block header `d` 预展开为 float buffer（probe q6_dfloat 4.96 vs q6_cur 5.45 ms/output head，约省 0.5 ms/step；需给 output/attn_v/down Q6 张量额外分配 d 数组并在 upload 后展开，注意 39 MB 额外显存和字段传递）。
- Q6 scale 字节合并加载 / 输出头 argmax 移设备端（后者收益预计 <0.5 ms）。
- router 选择阶段 64-lane 的 sigmoid/top-k 并行化（sel_only 约 1.4 ms/step，需谨慎保持严格 > tie 语义）。
- gu/qkvg 仍可试 Q4 perm helper 与 gate/up 成对共享 x/sx（probe 仅 0.4% 收益，优先级低）、或 Q4 scale 字节重排（需避免增加权重流量）。


## 11. 2026-12-27 优化：成对列共享输入（decode 14.04/14.19 → 16.13/16.28 tok/s）

本轮在持久化恢复后的 RX580 环境上继续优化，所有改动均通过完整 P1/P2 门禁（各 48/48）和 smoke anchor `33,354`。

### 11.1 实现

核心思路：Q4_K / Q6_K 的 permuted/factorized 点积中，多个输出列共享同一个输入向量块。让一个 64-lane subgroup 同时计算相邻两列，输入 `x0..x3`（以及 Q4 的 `sx`）每 block 只加载/计算一次，权重和 scale/min 仍按各列独立计算，每列的累加顺序与原单列路径完全一致，因此 bitwise 不变。

1. **Q4_K 成对 helper** `q4k_wave64_lane_dot_perm_pair`：
   - 同时计算两列 (`col0, col1`)，共享 `xp` 的 4 次 load 与 `sx`。
   - 模板包装 `q4k_wave64_lane_dot_pair<PERM>` 兼容非 perm 输入。

2. **Gate/Up MoE 成对**：`q4k_wave64_gu_moe_fused` 的 routed/shared 分支改为调用成对 helper，一次算出 gate+up。
   - 结果：P1/P2 14.04/14.19 → 14.78/14.89。

3. **QKVG 成对**：`sycl_qkvg_fused_t` 中 Q、K、V、gate 均按列成对：
   - K 在 `ROPE_IN` 下天然是 RoPE pair，直接用成对 helper；
   - V 对 Q4_K 和 Q6_K 都成对（新增 `q6k_wave64_lane_dot_pair`）；
   - 输出列数/unit 布局同步调整。
   - 结果：15.20/15.41（相对上一步再 +3%）。

4. **Down + combine 成对** `sycl_down_moe_fused_perm_pair`：
   - 支持 routed/shared 各自的 Q4_K 和 Q6_K（模型 27 层 MoE 中 14 层 Q4、13 层 Q6）；
   - 每 subgroup 处理 `j0,j1` 两列，每个 slot 共享 `act_perm` / `act`；per-output 累加顺序不变。
   - 结果：15.76/15.78。

5. **Q4_K / Q6_K GEMV 成对**：
   - `q4k_wave64_gemv_pair_t`：o_proj / dense down 等无 combine/post-RMS 的路径成对；
   - `q6k_wave64_gemv`：无 `combine_downs` 时（包括 130560 列的 output head）两列共享 x 成对。
   - 结果：15.89/16.06。

6. **Q6_K 成对 helper** 同时用于 QKVG V、down、gemv output head，进一步到 **16.13/16.28**。

### 11.2 验证结果（2026-12-27，重复两次一致）

```
P1: 48/48 PASS, decode 16.13 tok/s, prefill 15.93 tok/s
P2: 48/48 PASS, decode 16.28 tok/s, prefill 15.31 tok/s
smoke: [33, 354]
```

相对上一快照 13.91/14.03（同机恢复首测 14.04/14.19）提升约 **+15%**。

当前源码 sha256: `147d52bf93cb924d182d2f7ba94f880df21ff5e6eb919af5105e1f6a5dc03534`
备份：`backups/m5_sycl.cpp.pair_opt` / `backups/m5_sycl.pair_opt`。

### 11.3 仍可继续尝试

- 成对思路对 Q6 的 QKVG V/down/head 已合入；`M5_PERM_X` 关闭或 `M5_FUSED_RMS_POST` 开启时部分成对路径会回退到单列（正确性保留）。
- `router_fused` 的 last-subgroup selection 仍可并行化；目前约占 serialized profile 6ms/step（含 GEMV）。
- Q4_K/Q6_K 权重 block header 可考虑预展开为 float（如 Q6 的 `d`；probe 估计约 0.5ms/step），但需额外显存与上传变换，优先级低于已成对优化。
- `M5_FUSED_RMS_POST` 可重新在当前栈上 A/B（当前推荐配置未开启，rmsnorm_fused 仍独立 launch）。

## 12. 2026-12-27 第二轮：原生 fp16 转换、快速精确除法、Q4/Q6 scale 重排（16.13/16.28 → 20.29/20.65 tok/s）

在第 11 节成对共享基础上继续优化，P1/P2 均通过 48/48，smoke `33,354`。

1. **原生 `cl_khr_fp16` 转换替换位运算**
   - `f16_to_f32` / `f16_to_f32_hdr` 改为 `(float)sycl::bit_cast<sycl::half>(h)`。
   - 先用 `scripts/probes/half_probe.cpp` 在设备上遍历全部 65536 个 uint16 位型与旧实现对比：0 mismatch（含 subnormal/Inf/NaN）。
   - 结果：16.13/16.28 → 18.12/18.37。

2. **快速 correctly-rounded 除法 `m5_exact_div`**
   - 利用 `q=(float)((double)a/(double)b)` 只可能落在最近 float 或其相邻 ulp；只与精确中点比较一次即可消除 double-rounding，替代原先最多 32 次双精度修正循环。
   - `scripts/probes/test_div.cpp` 对 4000 万随机/边界 case 与旧实现逐位一致（0 mismatch）。
   - 结果：18.12/18.37 → 18.18/18.66（SwiGLU/gate/router/softmax/rmsnorm 均受益）。

3. **上传时重排 Q4_K 的 12 字节 scale 区（不增加显存）**
   - 每 144B block 的 8 组 (scale,min) 原为 3 字节位域混排；上传时重排成 8 个连续 12-bit 值 `sc | mn<<6`，仍存于原 12 字节内。
   - 热路径内每条 lane 由 3 次 byte load + 多次移位/掩码改为一次 16-bit load + shift；同时更新了 non-perm/fallback/embed 解码路径。
   - 结果：18.18/18.66 → 19.45/20.16。

4. **上传时重排 Q6_K 的 16 字节 int8 scale 区**
   - 每个 (half, is) 组所需 4 个 strided scale 字节改为连续 4 字节，lane 一次 32-bit load 取出 4 个 int8；更新 block_dot/single/pair Q6 helper。
   - 结果：19.45/20.16 → **20.29/20.65**。

5. **M5_FUSED_RMS_POST 与 perm 兼容修正（默认仍不开启）**
   - `m5_post_rms_arrive` 现在同时写 permuted 输出；成对 gemv/down 支持 post-RMS counter（每 pair 两次 arrive）。
   - 门禁通过但实测 decode 约 15.7/15.8 tok/s，慢于不融合，继续保持 opt-in；默认配置不设置 `M5_FUSED_RMS_POST`。

### 12.1 验证结果（重复两次稳定）

```
P1: 48/48 PASS, decode 20.29 tok/s, prefill 20.30 tok/s
P2: 48/48 PASS, decode 20.65 tok/s, prefill 19.45 tok/s
smoke: [33, 354]
```

相比本轮起点 16.13/16.28 提升约 **+26%**；相比 12-25 的 13.91/14.03 累计约 **+46%**。
源码 sha256: `d34fe4a13c77e6490cf4616a3f33f7a8cb71f5159d0f74e9b5ce89b72246116d`；备份 `backups/m5_sycl.cpp.pack_opt` / `backups/m5_sycl.pack_opt`。

### 12.2 后续仍可试

- 成对 → 四列共享输入（GU/QKVG/down/head 仍可进一步摊薄 x 加载与 sx），但寄存器压力/并行度需实测。
- attention KV cache 改存 half（当前 fp32 存 f16-roundtrip 值），可减半 KV 带宽并直接用原生 half 转换。
- Q6/Q4 header d/min 预展开为 float 缓冲（增加少量显存/带宽，收益需 A/B）。
- `f32_to_f16` 可类似验证原生 half 转换后替换（当前只在 KV 写入少量调用，收益预计很小）。

## 13. 2026-12-27 第三轮：GPU 事件计时 + 设备端 argmax + Q6 四列成对（20.29/20.65 → 21.27/21.35 tok/s）

1. **GPU 侧 event profiling**
   - 新增 `M5_GPU_PROF=1`：启用队列 `enable_profiling`，`M5_PAR_WAIT` 对 event 取 command_start/end 并累计每个 launcher 的纯 GPU 时间（与 host wall 同时打印）。
   - 当前 profile（9 步平均，每步约 47 ms GPU）：
     - `gu_dot_grouped` ~15.5 ms（最大热点）
     - `down_grouped` ~9.1 ms（本轮 Q6 quad 后继续下降）
     - `qkvg_proj` ~7.3 ms
     - `gemv_q6k` ~4.9 ms（output head + dense down）
     - `gemv_q4k` ~3.4 ms
     - `router_fused` ~2.2 ms、`attn_fused` ~2.2 ms、`rmsnorm_fused` ~1.7 ms、`silu_device` ~0.3 ms

2. **设备端 argmax，去掉全量 logits D2H**
   - 新增 `sycl_argmax`（256 threads / 4 subgroups）：严格保持“最大值相等取最小 token id”的 greedy tie 语义。
   - 只回传 1 个 int32，而不是 130560 个 float（522 KiB）；`M5_HOST_LOGITS=1` 或 `M5_DBG3=1` 时保留旧的全量回传路径。
   - `m5_sycl_generate` 和 CLI 改用 `r.h_argmax[0]`。
   - 结果：20.5/20.9 → 20.77/21.10。

3. **Q6_K GEMV 四列成对**
   - 新增 `q6k_wave64_lane_dot_quad`（仅 4 个输出累加器，无 Q4 的 min 项），用于 `q6k_wave64_gemv`（output head / dense Q6 down）和 Q6 MoE down。
   - Q6 output head 的单次 GPU 时间从约 2.45 ms 降到 2.35 ms。
   - 结果：Q6 down 也切到 4 列后 20.77/21.10 → **21.27/21.35**。

4. **测试后撤回**
   - GU Q4 quad（4 列）：寄存器压力/代码生成变慢约 4-5%，且内联 uint32 指针 load 触发 clspv 的 OpPtrAccessChain 校验 bug；用 byte load 绕过虽能编译运行但仍慢，撤回。
   - GU local-memory（256-thread workgroup 共享 8KB x）：受 clspv bug 限制同样退回 byte load，净结果慢约 4-5%，撤回。
   - 原始 x layout + `sycl::float4` 128-bit load：未获得硬件向量化收益，慢约 15%，撤回。
   - Router 两 expert 合并：GPU 无净收益，撤回。
   - `#pragma unroll 2` on Q4/Q6 pair loops：无收益，撤回。

### 13.1 验证结果（重复两次稳定）

```
P1: 48/48 PASS, decode 21.27 tok/s, prefill 20.99 tok/s
P2: 48/48 PASS, decode 21.35 tok/s, prefill 19.68 tok/s
smoke: [33, 354]
```

相比本轮起点 20.29/20.65 提升约 **+4%**；相比 12-25 的 13.91/14.03 累计约 **+53%**。
源码 sha256: `9ae6c7c5c491540f2e6e48d5a69b58e4b6c612dbc6ce8ba6a86cdedd4f40fc14`；备份 `backups/m5_sycl.cpp.gpu_opt` / `backups/m5_sycl.gpu_opt`。

## 14. 2026-12-27 第四轮：Q4 单累加器 + Q6 scale 标量化（21.27/21.35 → 21.20/21.62 tok/s）

1. **Q4_K 成对 helper 改为每列单累加器**
   - 由 `ad/am` 两个 factorized 累加器改为每块 `acc += ds*sq - mm*sx`（每列 1 个累加器），减少寄存器和指令。
   - P1/P2 门禁仍 48/48；实测约 21.2/21.6 tok/s。
   - 注意：此前非 factorized 是按权重 `Σ(ds*q-mm)*x`，与这里按 block `ds*Σ(q*x)-mm*Σx` 不同；本实现通过双门禁。

2. **Q6_K scale 加载标量化**
   - 去掉 hot Q6 helper 中 `int8_t scv[4]` 数组，直接 `uint32_t sw` 移位/符号扩展得到 4 个 `float ds`，避免私有数组可能的 spill。
   - 21.27/21.35 → **21.20/21.62**（P2 稳定提升约 +0.3）。

3. **测试后撤回**
   - Q4 四列成对（单累加器版）：spclv OpPtrAccessChain 校验 bug 仍阻止 32-bit/16-bit 指针 load；改 byte load 后虽能跑但慢约 3-4%，撤回。
   - 显式 `sycl::fma` 改写单累加器：门禁通过但略慢，撤回。
   - Q6 输出头 local-memory 共享 x（256-thread workgroup）：编译/运行通过且门禁 48/48，但净性能无提升/略降，撤回。

### 14.1 验证结果

```
P1: 48/48 PASS, decode 21.20 tok/s, prefill 21.07 tok/s
P2: 48/48 PASS, decode 21.62 tok/s, prefill 20.29 tok/s
smoke: [33, 354]
```

相比 12-25 起点 13.91/14.03 累计约 **+53%**。
源码 sha256: `85f0a7bb5a45487d004c657a48f4e27ab026f887af9f663572e74a791a8c0c0c`；备份 `backups/m5_sycl.cpp.singleacc_q6scalar` / `backups/m5_sycl.singleacc_q6scalar`。

## 15. 2026-12-27 第五轮：64-bit 连续 x 加载（Q4/Q6）+ Q6 转置输入布局（21.20/21.62 → 23.67/24.19 tok/s）

1. **Q4_K permuted 布局简化为恒等布局 + 两次 64-bit load**
   - 之前 perm 布局把每 lane 的 4 个 x 值转置到 4 个分离数组，需要 4 次 32-bit 标量 load。
   - 改为恒等布局：每个 lane 的 4 个 x 值本来就是连续的（lane*4+0..3），用两次 `uint64_t` load 取出 4 个 float，再将 bit 转回 float；Q4 pair/成对路径均更新。
   - 结果：21.20/21.62 → 23.06/23.52（+8.5%）。
   - 同时把 `d_*_perm` 缓冲改为正常缓冲的 alias，producer 在 pointer 相等时跳过重复写（净内存/存储略减，性能基本持平）。

2. **Q6_K 转置输入布局 + 64-bit load**
   - Q6 原先每 lane 取 x[t], x[t+32], x[t+64], x[t+96]（4 次分离 32-bit load）。
   - 新增 `m5_q6_perm_idx`：每个 256 块内 `[half:1][k:4][t:32]` → `[lane:64][k:4]`，每 lane 的 4 个 x 连续。
   - rmsnorm_fused / silu_device 额外写 Q6 布局缓冲 `d_h_q6` / `d_au_q6`；Q6 成对/四列 GEMV、Q6 MoE down、Q6 QKV V 使用两次 64-bit load。
   - 结果：23.06/23.52 → **23.67/24.19**。

3. **测试后撤回**
   - Q4_K 预展开 192B block（预存 ds/mm 浮点）：门禁 48/48 但权重流量 +33%，decode 约 20.4 tok/s，明显慢于 144B 紧凑布局，撤回。
   - typed uint32* local-memory GU 共享 x：编译/运行通过（绕过 clspv bug）但 LDS/occupancy 无净收益，20.3/20.5 慢于 pair，撤回。
   - typed uint32* Q4 四列 GU：20.9/21.0 慢于 pair，撤回。
   - 原始布局 float4 load：慢，撤回。

### 15.1 验证结果（重复两次稳定）

```
P1: 48/48 PASS, prefill 23.23 tok/s, decode 23.67 tok/s
P2: 48/48 PASS, prefill 22.00 tok/s, decode 24.19 tok/s
smoke: [33, 354]
```

相比 12-25 起点 13.91/14.03 累计约 **+71%**。
源码 sha256: `b7c1585dbcb6fa00048cba496f91a3461c3aa259277cfaa1f98e178ea002f047`；备份 `backups/m5_sycl.cpp.u64x_q6perm` / `backups/m5_sycl.u64x_q6perm`。

### 15.2 下一步想法

- 将 gate/up 权重在上传时按 32-bit word 交错（每 word 对打包成 64-bit），让 GU 一次 64-bit load 同时取 gate+up 两个权重/header/scale，减少一半 weight load 指令；需改上传布局和 GU/fallback 偏移。
- 将 Q6 QKV/attention 的 KV cache 存 half（当前 float 存 f16-roundtrip），减半 attention KV load 字节。
- 继续用 `M5_GPU_PROF=1` 跟踪热点占比。

## 16. 2026-12-27 第六轮：GPU 时钟/带宽诊断（当前 24.04/24.61 tok/s，尚未达到 50）

- 实测 RX580 默认 mclk 固定在 400MHz，读写带宽仅 ~58GB/s；通过 systemd `rx580-perf.service` 将 `power_dpm_force_performance_level=high`，mclk 提到 1500MHz，实测读带宽 ~164GB/s。**但 decode 速度基本不变**（约 24 tok/s），说明当前瓶颈不是显存带宽而是 GPU 指令/延迟；sclk 最高 1050MHz。
- 因此后续必须减少每权重指令数或使用更激进的实现方式（如手写 Vulkan/ACO 友好 kernel、更激进的多列共享布局等）；单纯提高带宽/预展开 metadata 收益有限。
- 本轮尝试并撤回：Q4 192B ds/mm 预展开（正确性脚本改动复杂，错误版本 24.7/25.3 但 token 错误；之前正确版本在低 mclk 下也更慢）、typed pointer x/权重重构（部分因 clspv OpLoad/OpPtrAccessChain 校验 bug，部分无净收益）、Q4 四列（22.6 慢于 pair）、Q6 local-memory（无净收益）、router 两 expert 合并（无收益）、-O3（无显著收益）。
- 当前最佳回退：`backups/m5_sycl.cpp.best_24t` / `backups/m5_sycl.best_24t`，源码 sha256 `dfd213e2a4209d0156cf68dcd78fd5636dbfaf3065945767c60e136b8472db89`，门禁 P1/P2 各 48/48，decode 约 24.0/24.6 tok/s。

## 17. 2026-12-28：magic-bit 小整数转 float（24.04/24.61 → 24.90/25.00 tok/s）

- ACO 反汇编显示 clspv 对 Q4 的 nibble/scale 转换 `(float)(uint)` 生成 `u2f32 + iand 0x80000000 + fadd` 三条指令；改为 2^23 magic-bit 技巧 `small_u_to_f(u) = bitcast<float>(0x4B000000|u) - 8388608.0f`（精确，2 条指令），覆盖 Q4 全部 nibble/scale/embed 路径。
- 门禁仍 48/48，P1/P2 decode 24.90/25.00 tok/s。
- 系统级：`rx580-perf.service` 已将 `power_dpm_force_performance_level=high` 持久化，mclk=1500MHz（读带宽 ~164GB/s），但瓶颈仍为 GPU 指令/延迟；sclk 上限 1050MHz。
- 备份：`backups/m5_sycl.cpp.best_25t` / `backups/m5_sycl.best_25t`，sha256 `409d35ee659c5ed7b1cc2beb424a637f2b8fb1a650ef02b7899bb6e7e0667858`。

## 18. 2026-12-28 第二阶段：Q6 276B 打包 + down 合并归约（25.00 → 26.25/27.08 tok/s）

1. Q6_K block 由 210B 重排为 276B：前 256B 按 [lane:64][k:4] 存 signed int8 q 值，随后保留按 [half][is] 分组的 16B scale，末尾 d half。
   - 每个 lane 用一次 uint32 load 取 4 个权重，省掉 ql/qh 多字节解包；Q6 GEMV/down/V 全部使用。
   - 门禁 48/48；26.36/27.01 tok/s（相较 25.0 提升约 +7%）。
2. down MoE 将每个 expert 的 subgroup 归约改为先在各 lane 上累加 ，循环结束只做一次 subgroup reduce（Q4 成对与 Q6 quad 均改）；门禁通过。
   - 结果约 26.25/27.08 tok/s。
3. 其他撤回：Q4 148B scale/min 字节拆分（26.0/26.18 略慢于 276B Q6-only 方案）；Q6 320B 预计算 ds 浮点（25.86/25.98 变慢）。
4. 系统保持 `rx580-perf.service` high performance（mclk 1500MHz）。

当前源码 sha256: `bc071e5087626aecae40356948f866b905412a11059923f067f5f914862d4488`；备份 `backups/m5_sycl.cpp.best_27t_laneacc` / `backups/m5_sycl.best_27t_laneacc`。

## 19. 2026-12-28 第三阶段：Q4 192B ds/mm + 64-bit 元数据加载（27.08 → 28.27/28.82 tok/s）

1. 统一所有 Q4_K 权重（含 token_embd）上传时重排为 192B block：前128B qs，后64B 为 8 组 (float ds, float mm)；更新 q4k_weight/block_dot/nonperm/perm/pair 全部解码路径，修正了此前只部分更新导致的 token 错误。
2. pair helper 中每个 subblock 的 ds/mm 改为一次 64-bit load（u64 → 两个 float），减少一次 load/列/block；门禁 48/48。
3. 结果：P1 decode **28.27 tok/s**，P2 decode **28.82 tok/s**（prefill 19.02/27.50 因首轮 JIT 编译不计入稳定值）。

当前源码 sha256: `f77ef16261b99e2742e226c885348486508c8f7a3498c8c3c289e30043b72d28`；备份 `backups/m5_sycl.cpp.best_28t` / `backups/m5_sycl.best_28t`。

## 20. 2026-12-28 第四阶段：GU Q4 typed-pointer 192 元数据（28.82 → 28.70~29.77 tok/s）

- 为 Q4 192B 布局增加 typed-pointer 版本：GU kernel 以 uint64_t* 读 ds/mm 元数据、uint32_t* 读权重，pointer 递增避免每 block 64-bit 地址乘法；GU GPU 时间进一步下降。
- 全 kernel 推广 typed-pointer 版本反而略慢（28.35/28.67），故仅保留 GU 版本。
- 当前稳定实测约 28.7 tok/s，单次最好 29.31/29.77；门禁 48/48。
- 备份 `backups/m5_sycl.cpp.best_29t` / `backups/m5_sycl.best_29t`，sha256 `3ff6c86809ce28bebf7678e014becb14540778065631d718ec73f495ff3ad7c8`。
