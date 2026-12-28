# RX 580 Strata SYCL/OpenCL 移植 — 进展笔记（2026-12-17 更新）

## 当前状态（2026-12-17 晚）
手术验证成功一半：uc2.spv 通过 spirv-tools 解析+校验（独立构建的 spirv-val 验证该模块
0.03s/12.9MB 通过，**校验器无罪**），且 **vtn/spirv_to_nir 完整跑通**（RUSTICL_DEBUG=nir
打印出特化前 NIR：11 张表以 `decl_var constant uint64_t[256] iq2xxs_grid={...}` 带完整数据
存在，kernel=iq_embed_rows 全内联为单函数，ptr_size=64，workgroup_size 变量）。
**新墙 = vtn 之后的下游编译阶段内存爆炸**：uc2 / strip(去死常量) / noinit(去初始值) /
no_variants 各版本全部爆（12-26G cgroup 上限被杀，~10GB/min 单线程增长）。perf 采样：
唯一活跃线程 = rusticl "clctxworker0" 作业队列（platform.rs:97，cpu/2 worker），
递归(0x3b9993 重复帧)+malloc churn，热点全在 libRusticlOpenCL 静态层（47.7MB，含
spirv-tools/vtn/NIR/ACO；无符号，调试链接指向缺失的 dbgsym）。
已排除：spirv-tools 校验、fp16 类型（0）、root_sync（0）、kernel variants（no_variants 仍爆）、
死常量（strip 仍爆）、vtn 本体、**OpenCL.std mad（uc2mad 替换版仍爆死于 12G）**。
**对照实验：prog_000.spv（4.3KB）buildspv 即时 rc=0 通过 → 管道健康，爆炸为 iq_embed_rows
大内核内容特有**。结构：入口包装函数 0x29e1 很小；**0x1db0（名 dpct_kernel_name<…>，6664 词）
才是深度展开的反量化主体 = 编译怪物**。源码链路：dump(kernel.rs:1129) 之后 →
compile_nir_variant(lowering) → NirKernelBuild::new(kernel.rs:509) → **SharedCSOWrapper::new =
create_compute_state（gallium→radeonsi→ACO 机器码生成，构建时同步执行）** → 爆炸点在此窗口内
（lowering 或 ACO，待符号定位）。**~/.cache/mesa_shader_cache 存在（14MB）→ 一次成功编译或可
入盘缓存，后续引擎启动受益**。本地 rustc/cargo 1.99.1 + meson 1.12.1 齐全 → 死局时可构建
带符号 rusticl 定位（构建已完成，见下）。
关键日志：usm-shim/{nir-dump,uc2mad,novariants-build,strip,uct-run,uct-prog000,uct-gdb}.log；
工具：deb-src/ 下 spirv-tools 2026.1（USTC+gh-proxy 获取）。

**12-17 晚重大进展**：(1) 内存墙 >44G 实测（26G cgroup+18G swap 仍爆 137）。(2) 本地符号化
rusticl 构建完成（mesa 26.2.4+llvm-22-dev/bindgen/mako/libelf/bison/flex；构建目录 tmpfs；
llvm-18/21 目录改名防 clang-sys 误选）。(3) **assert 构建抓到现场**：SIGABRT = nir_validate
在 compile_nir_to_args(kernel.rs:728, nir_pass! 宏 post-pass 钩子) 报 deref_cast 模式违规
(instr->modes & parent->modes, nir_validate.c:350)——源头 = dpclang 对变量 id 直接 OpBitcast
成 CW 指针（workgroupId 当地址，381 处），vtn 转出 system→global 非法 cast；**prog000 同违规
但系统构建（NDEBUG 无校验）容忍且正常** → 普遍伪影非爆炸直接原因，但非法 NIR 流入后续 pass
疑为爆炸根源。(4) release 版 nir_pass! 宏 = 裸调用（无 NIR_SKIP）→ 系统构建忽略 NIR_SKIP；
已补丁 release 宏加 skip 钩子。(5) 观测构建 = b_ndebug=true 重建（无校验+保留标记+符号+skip）
→ 定位爆炸 pass 后 NIR_SKIP 可直接当引擎 workaround。uc2 构建先完成 16 轮瞬时 meta kernel
NirKernelBuild，真内核在 CTA 循环验证点中止。

**12-17 深夜突破（真凶锁定）**：观察构建（b_ndebug=true + 逐 pass PROG 标记）完整复现爆炸：
**nir_opt_deref 在 compile_nir_to_args 的不动点循环里每轮都报 progress（119,232 次！其余
10 个 pass ≤20 次即收敛）= 无限循环 + 每轮分配 = 40GB 爆炸根源**；死点 = iter 119225。
根因链完整版：dpclang 把 __spirv_BuiltInWorkgroupId（Import+Constant 装饰的 builtin）
OpBitcast 成 CrossWorkgroup 指针（381 处同型模式）→ vtn 将 CW 映射为 nir_var_mem_global →
生成 deref_cast(system→global) 模式交集为空的非法 NIR → NDEBUG 构建不校验直接放行 →
nir_opt_deref 对非法链无限"优化"振荡。另：NIR_SKIP 在 NDEBUG 构建失效（nir.h:5226
should_skip_nir 存根恒 false）。
对策（进行中）：CTA 循环加 200 轮上限补丁（kernel.rs；其余 pass ≤20 轮收敛不受影响，
deref 病态循环截断，内存有界）→ 重建 + cap-run.log 测试。若 rc=0 = prog_001 首次构建
成功 → 转引擎全测；若下游再爆 = 未收敛 deref 态伤及后续 → 转 vtn bitcast 根修
（vtn_handle_bitcast @ vtn_alu.c:1443 / deref_cast 生成点待挖）。

**12-17 深夜续（cap 连锁反应与真修复）**：CTA 200 轮 cap 生效（build5/6 均见
"CTA: iter cap 200 hit"@line1115）→ 构建深入 → 又发现 **opt_nir 同样振荡**（build5 中
136k+ 轮；归属变体待定）→ 加同款 cap（build6）→ Default 变体 opt_nir 4 轮收敛后
**SIGSEGV**：core（252MB，clctxworker0 线程）符号化定位 = **nir_lower_explicit_io 对
deref_buffer_address/array_length/deref_mode_is 内禀函数做 nir_src_as_deref(src[0]) 得
NULL**（nir_lower_explicit_io.c:1851，compile_nir_variant Default @ kernel.rs:1076）。
这些内禀函数**只有 vtn 生成**（vtn_variables.c:3183/3269/3293/3299），而 CTA 第 1 轮
dump 中为零 → **判定：deref 的 200 轮振荡变换污染了内禀函数源操作数，cap 冻结了损坏
状态**。另澄清：16 轮 NirKernelBuild = prog_001 的 16 个 SPIR-V 函数各被编译（非
meta-kernel）。**当前修复（build7 测试中）：① CTA 循环 + opt_nir 内跳过 nir_opt_deref
（deref 链交由 explicit_io 正常 lowering，无需该优化）② explicit_io 三处 NULL 保护
（deref && …）③ 双 cap 保留兜底**。若 rc=0 → prog_001 首次构建成功 → 引擎全测
（run-test.sh + shim；补丁库已在系统路径）；若再败 → 按标记/core 继续。

**12-17 续（cap4 → 根修）**：build7（deref 跳过 + explicit_io NULL 保护×3）→ Default
变体完整走通（"variant Default done"）→ **新崩溃 = NIR 序列化器**（磁盘缓存写入）：
write_deref→write_lookup_object 对**未注册变量**断言失败（NDEBUG 下 assert 编译掉 →
entry->data 空指针 SIGSEGV；core 514MB 符号化确认，nir_serialize.c:111）。此时 CTA
第 1 轮 dump 中无此类内禀函数 → 判定损坏 = 非法 deref 引用的变量被 pass 清除成孤儿。
**追踪 bitcast 链全活**（非死代码）：%20=load(workgid+8)、%27=load(workgid+32) 元数据 →
喂 tokens[%20]、imul、float buf 索引、<<10 —— dpclang"每工作组元数据表"模式，必须合法
通过全管线。**根修落点 = vtn_pointer_from_ssa（vtn_variables.c:2048）**：对"源已是
deref 且 mode 冲突"的转换，把父 mode OR 进 cast（→ system|global 多 mode deref：
验证合法、序列化器原生支持、mode-set 检查仍命中目标位、lowering 语义不变）。
**build8（根修+保留 deref 跳过/NULL 保护/双 cap）测试中（cap5-run.log）**。
若 rc=0 → 引擎全测；补丁栈最终形态 = vtn mode-OR 根修（可选：回退 deref 跳过以恢复
优化质量）+ shim 手术 + 环境变量 workaround 集。

**12-18 凌晨（deref 回退 + build9 = 当前栈）**：prog_000 基线回归测试发现 build8
（deref 跳过版）**打破基线**：prog_000 从恒 rc=0 变为 SEGFAULT（崩溃点 = variant Default
done 之后）→ **nir_opt_deref 并非可选优化：下游依赖 deref 优化后的 NIR**（其递归
deref_used_for_not_store 在畸形链上崩溃，-O2 行号归属不可靠）。回退 deref 跳过（build9）
后 **prog_000 恢复 rc=0 ✓✓**。当前安装栈 = ① vtn mode-OR 根修（vtn_variables.c:2048，
使 bitcast-from-builtin 的 cast 合法化——dump 显示父级变为 mov 非 deref → 验证规则
(mode≠0) 通过）② explicit_io 三处 NULL 保护 ③ CTA/opt_nir 双 200 轮 cap 兜底
④ deref 已恢复 ⑤ 全部插桩标记（eprintln，stderr 无缓冲）。**uc2 终极验证运行中
（uc2-build9.log，core 捕获开启）**：若 deref 在合法 cast 上收敛 → rc=0 = prog_001
首次全构建成功 → 立即引擎全测（run-test.sh + shim + workaround 集，验证推理输出）；
若仍振荡 → cap 兜底冻结 → 按新崩溃点继续。教训记录：任何补丁必须过 prog_000 基线回归。

**12-17 深夜 breakthrough（双手术完成，prog_001 首次全构建成功 rc=0）**：build9 的 vtn
mode-OR 根修确实止住了 deref 振荡（uc2 的 opt_nir **5 轮收敛**，不再是 119,232 轮），但
仍 SIGSEGV——崩溃点下移到 **NIR 序列化器 write_lookup_object**。给 nir_serialize.c:107 加
UCT-SER 诊断重建后确认：未注册对象 = load_const / var-deref（modes=0、var=0x100000000 垃圾），
HashMap 序非确定 → 崩溃位置逐run漂移。**真凶 = LUT 手术 sc 传播不完整**：11 张表已翻成
UniformConstant(sc=0)，但 dpclang 取表用地址算术链 `bitcast(table)→AC→bitcast→AC→load`
（共 63 条指令），链结果类型仍是 sc=5 → vtn 对"sc=0 表 + sc=5 链"构建 storage-class 失配
deref → NIR 损坏 → 序列化器撞未注册对象。**修法 = 不动点传播**：任何 base 为 sc=0 指针的
bitcast/access-chain，结果类型改指 per-pointee 的 sc=0 克隆（共享的 sc=5 类型留给内核参数
链不动）；传播后 63 条链指令重定向，uc2_lut2.spv 过校验。
**同时完成 builtin-load 手术**（fix_builtin_loads.py → shim `spirv_fix_builtin_loads`）：
dpclang 把 SYCL `this_work_item::get_group/get_local_id` 降成"读 builtin 结构体字段"
（`OpBitcast builtin_var→AC(const off)→OpLoad`）；vtn 把 builtin 物化为 system 值 →
bitcast+AC 构建非法 system→global deref cast（= 40GB 振荡真凶）。手术 = 把每条此类 load
换成干净 system 值路径 `%vec=OpLoad %v3ulong %builtin; %r=OpCompositeExtract %ulong %vec
<off/8>`，并删除死 bitcast/AC 链（vtn 也会翻译死指令，必须删）；新 id 取 0x200000+，
header bound 相应抬高。component 映射 = 字节偏移/8（#1 workgid+8→comp1=get_group(1)=t✓）。
**两手术并入 shim.cpp `clCreateProgramWithIL`**（顺序 dedup→strip→LUT 传播→builtin-load，
另加 SHIM_DUMP_XFORM 导出变换后 IL 供离线核对）。移植中修掉 3 个 C 端口 bug：
① LUT `out_len` 漏乘 4（每克隆类型 4 词）→ 输出截断；② builtin fix 未拷贝 SPIR-V header
（magic/version 全零）→ 非法模块；③ 替换指令 header 字序写反（`(op<<16)|wc` 应为
`(wc<<16)|op`）→ OpLoad header 字节 swapped。**验证**：修后 shim 的 C 输出 xform_000.spv
与 Python 原型 uc2both_v2.spv **逐字节 identical（cmp 通过）**，buildspv 直测 **rc=0 /
build status 0**——prog_001(iq_embed_rows) 首次全构建成功。诊断库（UCT-SER abort 版）仍在
系统路径；引擎全测进行中（run-test.sh + shim + workaround 集）。

**12-17 引擎全测结果（重大突破 + 新墙）**：shim 双手术在真实引擎中生效，**prog_000 /
prog_001(uc2，40GB 怪物) / prog_002 全部 BuildProgram rc=0 编译通过**——prog_001 数日来
首次构建成功！但 **prog_003（gr_norm_rs warp-reduction）失败** → 引擎异常 prefill.cpp:6463。
根因 = **第三个独立 dpclang bug（循环结构，pre-existing，非我的手术引入）**：prog_003 的
orig 与 xform 均含非法 `OpLoopMerge %for_body_i53 %for_body_i53 Unroll`（merge==continue，
spirv-val 2026.1 + vtn 均拒 "Merge Block and Continue Target must be different ids"）。
warp_sum 归约循环正确结构应为：header(`%for_cond_i49`) 内 `OpBranchConditional (o==0)
%_exit57 %for_body_i53`（o==0→exit57，o!=0→body），body 回跳 header；故 OpLoopMerge 应
= `merge=%_exit57（真实出口）, continue=%for_body_i53（body）`。dpclang 错把 merge 也设成
body。第二处 `%for_body_i_0`（header `%for_cond_i_0`，exit `%if_end15`）同型。**修法 = 第四个
shim 手术 `spirv_fix_loop_merge`**：对每个 `OpLoopMerge %X %X`，在 header 内找
`OpBranchConditional %c %A %B`（A、B 其一 ==X=body，另一=exit），重写为 `merge=exit,
continue=body`。**已实现并验证**：fix_loop_merge.py 原型 → prog_003 过 spirv-val；C 版并入
shim（顺序 dedup→strip→LUT→builtin→**loop_merge**）后 buildspv+shim 全管道跑 prog_003
**rc=0 / build status 0**，C 输出与 Python 原型 prog003_final.spv **逐字节 identical**。
注：prog_003 的 SubgroupLocalInvocationId 是标量 uint（builtin 手术正确跳过——直接 load 无需修）；
6 处被改的是 WorkgroupId/LocalInvocationId/WorkgroupSize 的 bitcast 模式（v3ulong，comp0）。
prog_003 之前从未触及（引擎过去崩溃在 prog_001），故该 bug 今日才暴露。

**12-17 续（第 5 个修复：NULL 可选指针参数）**：四程序全编译 rc=0 后，引擎在 **gr_norm_rs**
的 `clSetKernelArg` 崩溃：`UR_RESULT_ERROR_INVALID_VALUE` @ prefill.cpp:6463（catch 块）。
真因**非** SPIR-V：编译后的内核签名（OpFunctionParameter）为 `(R uchar*, w_norm float*, eps float,
rs float*, xn16 ushort*, **xn16_lo uchar***, ldx ulong)`——idx=5 = `xn16_lo` 是**指针**，
prefill.cpp:6097 传 `nullptr`（可选参数，内核以 `if (xn16_lo)` 判空跳过写入，kernels.dp.cpp:164
等）。**shim 的 clSetKernelArgMemPointerINTEL 对 NULL 早退 CL_INVALID_VALUE**（reg_find MISS）。
**rusticl 其实原生支持空指针**：api/kernel.rs:450 `if ptr.is_null() || (*ptr).is_null() →
KernelArgValue::None`，launch 时 core/kernel.rs:1935 `add_values(null_ptr=[0u8;8])` → 内核见到
真正的 NULL。**修法（shim，非 SPIR-V）**：clSetKernelArgMemPointerINTEL_shim 对 `p==NULL` 改为
`R.SetKernelArg(kernel, idx, sizeof(cl_mem), &null_mem)`（null_mem=NULL）放行 → rusticl 映射为
None → 内核判空跳过。标量参数（idx=2 eps / idx=6 ldx）走普通 clSetKernelArg：防御路径 reg_find
对非指针值 MISS → 落回普通按值传递，rusticl 当 Constant 处理，不受影响。

**NULL 修复验证成功（引擎全测 engine-test3.log）**：gr_norm_rs `idx=5 ptr=NULL → null cl_mem
(KernelArgValue::None) (0)` → `NDRangeKernel ... rc=0`——**gr_norm_rs 内核成功启动**！四程序
(prog_000–003) 全编译 + 启动。**新墙 = prog_004/005（bf16 GEMM）**：`Unresolved external reference
to __devicelib_ConvertBF16ToFINTEL` → cublasGemmEx status 999 → 引擎退出（prefill.cpp:6463 catch）。
prog_004=k_p_bf16、prog_005 共需 **9 个 Intel devicelib 函数**（__devicelib_ConvertBF16ToFINTEL +
Vec1/2/3/4/8/16、__devicelib_ConvertFToBF16INTEL + Vec 变体）——bf16↔fp16/fp32 转换软件仿真
（Polaris10/gfx803 无原生 bf16）。**实现已存在** `/usr/lib/dpcpp-6/llvm/lib/libsycl-fallback-bfloat16.spv`
（dis 确认 9 函数全在），但 **rusticl 的 libclc 不提供** → SPIRV-Tools linker（linker.cpp:514）报
unresolved。启动警告 'Patched Mesa libclc not detected'（指向 karolherbst/mesa-libclc）。rusticl 经
`nir.inline(lib_clc)`（kernel.rs:760）+ SPIRV-Tools linker 解析外部引用。**候选修法**：(a) 把
libsycl-fallback-bfloat16.spv 合并进 libclc（/usr/lib/clc/spirv64-mesa3d-.spv，需确认动态加载）；
(b) shim 在 clCreateProgramWithIL 前预 link devicelib（需接 spirv-tools linker）；(c) 引擎侧避开
bf16 GEMM 路径；(d) 装 patched mesa-libclc。**方向待定，已报用户**。

**12-18（第 6 修复：devicelib 内联手术；用户拍板"按照 a 来"+ 问 fp32 可行性）**：
机制调查反转了方案：rusticl 常规构建路径 `create_build_closure`（program.rs:1160）
`do_link([spirv], is_lib)` **只链接内核自身、libclc 根本不在链接输入里** → 内核里
dpclang-6 留下的 `__devicelib_*INTEL` 未解析 import 直接死
（"Unresolved external reference"，spirv-tools linker.cpp:514）。libclc 的真正用途是
NIR 级按名解析（vtn_opencl.c mangle_and_find + kernel.rs:760 `nir.inline(lib_clc)`），
但 SPIR-V 链接先死、到不了那一步 → **纯 libclc 合并（原方案 a）不够，必须 shim 手术**。
全引擎扫描：**仅 prog_004（k_p_bf16，bf16 GEMM）有 1 个 import
`__devicelib_ConvertBF16ToFINTEL` + 2 处调用**；且该函数体 = bf16→**fp32** 精确加宽
（load ushort → UConvert uint → <<16 → bitcast float，直线代码）——**内核计算 side 本来就是
单精度**（用户直觉吻合；bf16 只是存储格式，gfx803 无原生 bf16/fp16 ALU，硬件层也走 fp32 仿真）。
手术（fix_devicelib.py 原型 → shim `spirv_fix_devicelib`，管道位置 loop_merge 之后）：
每个调用点替换为 桥接 OpBitcast(struct{ushort}*→ushort*，布局相同) + 4 条内联体指令，
**末条 OpBitcast 复用原调用结果 id**（下游 OpPhi 等引用保持有效）；删除 import 声明块 +
其 OpName/OpDecorate；补 `%_ptr_Generic_ushort` 类型（插在最后一个 OpType* 后）；新 id 从
旧 bound 起分配、header bound 抬高。**坑再现一次**：SPIR-V header = `(wc<<16)|op`，
初版写成 `(op<<16)|wc` → 验证器报 "OpSourceExtension wc=32"（0x00200004 被当 header），
纠正后 spirv-val 通过。**验证**：C shim 全管道跑原始 prog_004 → 输出与 Python 原型
**逐字节 identical**，buildspv **rc=0**。另：libclc 合并版已装
（/usr/lib/clc/spirv64-mesa3d-.spv，spirv-link `--create-library --allow-partial-linkage
--use-highest-version`，1.0→1.4；备份 usm-shim/spirv64-mesa3d-.spv.pre-devlib-backup）——
对本路径已属冗余但无害（成功编译即证明兼容），保留。上游 libclc 自带 3 个未解析 Import
（含 `__clc_flush_denormal_if_not_supportedf`，声明无体）= "patched libclc" 警告所指的另一
层面问题，rusticl 逐内核链接时死代码消除使其不发作。

**12-18（第 7 修复：CompileProgram/LinkProgram 选项手术；engine-test4 揭示的独立暗雷）**：
engine-test4 实测 prog_000~003 全部 BuildProgram rc=0 + 内核启动 rc=0，但 prog_004 死在
**clCompileProgram → rc=-66（CL_INVALID_COMPILER_OPTIONS）**——注意 prog_004 走的是
CompileProgram 而非 BuildProgram（DPC++ 对该程序选了 separate-compile 路径），而选项剥离
此前只装在 BuildProgram 里。engine-test3.log 第 219 行证明 **-66 从 test3 起就存在**，
只是被 devicelib 问题掩盖在前、从未单独处理过。rusticl 侧机制（core/program.rs
`CompileOptions::new`，api/program.rs:425 调用）：tokenize 后**白名单外的任何 token 直接
Err**——`-ze-opt-greater-than-4GB-buffer-required`（L0 命名，非 Intel 那个
`-cl-intel-...` 别名）就是雷；`-cl-fp32-...` 其实被白名单接受。LinkOptions::new 更严
（连 `-cl-fp32-...` 都不收）→ clLinkProgram 同雷（-67 CL_INVALID_LINKER_OPTIONS）。
修复：剥离逻辑抽成 `sanitize_build_opts()` 共用，clCompileProgram（-66 时）与
clLinkProgram（返回 NULL 且 -67 时）都加**同样的剥 token + 重试**；失败调用发生在所有
程序有效性检查之后（rusticl 顺序：设备/程序校验 → 选项解析），重试同一 program 对象安全。
**engine-test5/6 结果与第 8、9 修复（adapter 调用形态暗雷）**：
test5：prog_000~003 全部编译+启动 rc=0；prog_004/prog_005 的 CompileProgram 选项修复生效
（双双 rc=0，异步提交）；prog_004 的 k_p_bf16 **完整编译到 CSO**（Default+Optimized 双
variant、NirKernelBuild ×2 done——每个内核 = 2 次 NirKernelBuild，kernel.rs:1217）。
prog_005 = **纯 devicelib 库程序**（14 个 Inline 转换函数含 ConvertFToBF16/ToFI 全 vec 宽度，
0 内核）= DPC++ library 流程的库半边。随后 DPC++ 调 **clLinkProgram(n=2)** → SIGSEGV。
test6（带 crash handler）定位：**UR adapter 的 clLinkProgram 调用点只压 3 个栈参数**
（objdump 3b820 wrapper：push &local / push 0 / push 0）——adapter 的结果码局部变量
（cl_int，调用后 `mov -0x1c(%rbp),%edi; cmp $-42; test` 读取）落在 **event 槽（arg9）**，
而 **arg10（errcode_ret）= 未初始化栈垃圾**。shim wrapper 解引用垃圾 → **#GP（内核以
si_addr=0 上报 SIGSEGV）**。clCompileProgram 调用点（3d803）同型：arg10（event）= 垃圾
（test6 侥幸未炸：提前错误路径没写它）。修复：**LinkProgram** wrapper 永不触碰调用方
errcode_ret，改用本地 cl_int 接 rusticl 结果；识别 adapter 形态（event≠NULL 且无等待列表）
时给 rusticl 传 event=NULL（防止它写事件句柄盖掉 adapter 的 cl_int），并把本地结果码
**4 字节回写 event 槽**（= adapter 真正读取的位置，成功=0/失败≠0 语义正确）；-67 剥离重试
改用本地码。**CompileProgram** wrapper 给 rusticl 传 event=NULL（adapter 只读返回值）。
crash handler 修两条：打印后 `_exit(128+sig)`（原 SA_NODEFER 版故障指令无限重执行 →
test6 刷 2500 万行/1.7GB **撑满根盘**）+ sigaltstack。**磁盘抢救**：gzip test6 日志
（1.7G→10M）、swapoff+rm swapfile2（6G，0 使用；swapfile 8G 仅 6.2M 使用暂留）→ 根盘
100%→80%（25G 余）。**engine-test7 运行中**。

**engine-test7 结果与第 10 修复（USM 类型枚举错位 + 小分配对齐）**：
test7（link/compile 修复后）：**prog_004+prog_005 link 成功（err=0）、k_p_bf16 CreateKernel
成功并真实启动执行（NDRange dim=2 gsw0=256 rc=0，多次）**，引擎跑完整个 MoE prefill 管道
（broadcast/swiglu_pair/gather_rows16 全部 rc=0），最终死于 host 异常
`get_pointer_type() failed`（prefill.cpp:6463 catch）。定位链：
1. 抛出点 = prefill.cpp 的 `dma_direct()`（163-193 行）：对 expert blob 所在 **2MiB bucket
   两端合成地址** `(key<<21)`/`((key+1)<<21)-1` 调 `sycl::get_pointer_type` 判断是否
   host-USM（决定 DMA 直拷 vs staging）。无 try/catch → 异常直达 run_impl catch → exit(1)。
2. gpt-test 最小复现（usm-shim/gpt-test.cpp，dpclang 编译）+ SHIM_VERBOSE 日志揭示**两层 bug**：
   a. **DPCT fork 枚举错位**：DPC++ 确实经 clGetMemAllocInfoINTEL 查询类型，但其内部映射与
      cl_ext.h **错一位**——shim 按 cl_ext.h 返回 DEVICE(0x4198) 时 DPC++ 判为 host、
      HOST(0x4197)→unknown、SHARED(0x4199)→device、UNKNOWN(0x4196)→shared。正确值应为
      **host→0x4198、device→0x4199、shared→0x4196、unknown→0x4197**（shim 已改返这些原始值，
      注释详见 shim.cpp case 0x419A）。
   b. **未注册指针返回 CL_INVALID_VALUE → DPC++ 抛异常**（= 引擎死因）：bucket 边缘地址必然
      未注册。现改返 DPCT 版 unknown(0x4197) → get_pointer_type 得 usm::alloc::unknown →
      dma_direct 走 non-USM fallback，不抛。
   c. **小分配对齐 bug**：DPC++ 传 alignof(T)=4 给 clHostMemAllocINTEL，shim 直接
      posix_memalign(4,...) → EINVAL → malloc_host(256B) 返回 NULL（gpt-test 实测）。
      已修：host/device 路径对齐统一 round-up-2^ + 64 下限（满足任何 ≤64 的合法请求）。
3. 验证：gpt-test 全探针归位（device=2 host=1 shared=3 unregistered=0 bucket-edge=0 无抛出，
   小分配成功）。**engine-test8 运行中**。
磁盘事故备忘：test6 的 crash-handler 无限重执行刷 1.7GB 日志撑满根盘（100%）；已修
handler（打印后 _exit + sigaltstack）、gzip 旧日志、swapoff+rm swapfile2（6G，0 使用）→ 80%。

**engine-test8/9 与第 11 修复（kernel 级 work-group 上限 512 假值）**：
test7 的 get_pointer_type 修复生效后（dma_direct 不再炸），引擎推进到 **PLE post-ops**
（native_ple_postops_batch 的 rms_rep_kernel）才死：`NDRangeKernel lws=[1024,1,1] → rc=-54`
（CL_INVALID_WORK_GROUP_SIZE），引擎报 "Total number of work-items in a work-group cannot
exceed **512** for this kernel"（DPC++ host 侧校验，消息串在 libsycl.so.8）。随后退出清理
阶段 `NativeDense::~NativeDense → sycl::free → shim clMemBlockingFreeINTEL（内部 R.Finish
排空）→ rusticl flush 丢 Event → glibc "corrupted size vs. prev_size" → abort(134)`（堆损坏，
次要问题，待 -54 解决后观察是否仍在）。
实测链（shim 增强日志 + devcap-probe）：
- 引擎请求 lws 总大小 1024（gws=[16384,1,1]，rms_rep 内核按 1024 线程/work-group 调优）；
- DPC++ 失败后查 `clGetKernelWorkGroupInfo(0x11B0=CL_KERNEL_WORK_GROUP_SIZE)` → **rusticl 答 512**
  （0x11B1=COMPILE_WORK_GROUP_SIZE 答 0）→ 据此拒绝 1024；
- 设备级报告完全正常：CL_DEVICE_MAX_WORK_GROUP_SIZE=1024、MAX_WORK_ITEM_SIZES=[1024,1024,1024]
  （RX 580 2048SP radeonsi/polaris10/ACO 实测，有无 shim 一致）；
- 512 来源 = rusticl kernel 级 `max_threads_per_block → compute_state_object_info.max_threads`
  （CSO info，双 variant 取 min；radeonsi  legacy 路径未实现 get_compute_state_info 的
  某条 fallback 给出保守 512）——与硬件真实能力（SI 支持 1024）不符。
修复（shim）：拦截 0x11B0，**只升不降**地抬到设备最大值（GetDeviceInfo 0x1004 缓存），
DPC++ 即放行 1024 线程 launch。**engine-test10 运行中**。遗留观察项：退出清理堆损坏
（若 -54 修复后仍 abort 再深挖）。

**engine-test10 深挖与第 12 修复（LocalSize 固定大小注入）**：
KGWI 覆盖（512→1024）让 DPC++ 放行后，rusticl 仍在 enqueue 内部拒绝（-54，
"Non-uniform work-groups..."误报消息）——rusticl 用**同一个 CSO 值**做校验
（api/kernel.rs：`threads > k.max_threads_per_block → CL_INVALID_WORK_GROUP_SIZE`）。
追根溯源（radeonsi 源码）：
- `si_get_compute_state_info → si_get_max_workgroup_size`（gfx/si_compute.c/si_shader.c）：
  **可变块大小**内核返回 `compute_caps.max_variable_threads_per_block`；
- `SI_MAX_VARIABLE_THREADS_PER_BLOCK = 512`（si_pipe.h:104），注释直说原因：
  **"pack a 3D block size in 1 SGPR"**——si_compute.c 的 dispatch 打包
  `value = block[0] | (block[1]<<10) | (block[2]<<20)`，**每维 10 位（≤1023）**，
  1024 会溢出进相邻维度字段 → **可变大小 1024 在此驱动上物理不可行**，512 是真上限；
- **固定大小**内核不走该打包（size 编译期内置、不读 workgroup-size sysval）→
  `si_get_max_workgroup_size` 返回 local_size 乘积 = 1024 ✓。
另一关键确认（排除全端口维度错位疑虑）：引擎源码用 dim-2（`range(1,1,X)` +
`get_local_id(2)`），但**编译后的 SPIR-V 读的是 LocalInvocationId 第 0 分量**、launch
也落在 dim-0（gws=[16384,1,1]）——dpct/dpclang 工具链对内核与 launch **端到端转置且
一致**，端口自洽，无静默错算。
而 rms_rep_kernel **硬编码 BlockSize=1024**（步长 1024 的列循环 + 32-warp local-memory
归约 + `BlockSize/32` 部分和），必须以恰好 1024 线程运行 → 唯一出路 = **固定大小编译**。
SPIR-V 机制：`OpExecutionMode %kernel LocalSize 1024 1 1`（opcode 16、mode 17）→
vtn 置 `workgroup_size_variable=false + workgroup_size=[1024,1,1]`（spirv_to_nir.c）→
rusticl 报告/允许 1024、enqueue 要求 lws==[1024,1,1]（引擎正是这么launch 的）；
Optimized variant 从克隆 NIR 继承固定大小（rusticl 仅在 non-zero LocalSizeHint 时覆盖，
未注入 hint）→ min(1024,1024)=1024 ✓。
实现：shim 手术 `spirv_fix_workgroup_size`（CreateProgramWithIL 管道、devicelib 之后）：
按 OpEntryPoint 名子串白名单匹配（内置 "rms_rep_kernel"，env `SHIM_FIXED_WGS_KERNELS`
逗号分隔可覆盖扩展），在最后一个 OpEntryPoint 后注入 LocalSize；已有 LocalSize 则跳过；
不新建 id、bound 不变。**离线验证**：prog_026 注入后 spirv-val OK、BuildProgram rc=0、
dis 显示 `OpExecutionMode %140 LocalSize 1024 1 1` 位置正确（原有 ContractionOff 不受影响）。
**engine-test11 运行中**。后续风险：引擎更深处可能还有其他 1024-tuned 内核
（elementwise/sampler/native_gr_norm 共 ~32 处 1024 引用）→ 届时按日志加白名单即可。

**engine-test11 与第 13 修复（OpEntryPoint interface 补全）**：
LocalSize 注入生效：**两个 rms_rep 程序都以 lws=[1024,1,1] rc=0 启动**（rusticl 校验
threads≤max_threads_per_block(固定大小=1024) 通过、required-size 匹配通过）。随后
**prog_028（gate_kernel_558e90）** 构建失败 rc=-11，spirv-val 报
`Interface variable id <57> is used by entry point '...gate_kernel_558e90EE' id <185>,
but is not listed as an interface`（`%57 = OpVariable UniformConstant`，在函数 20 里被
`OpBitcast %_ptr_UniformConstant_uchar %57` 引用，入口点 %185 调函数 20）。**判定：dpclang
原生 bug**——对原始 SPIR-V 只应用 loop-merge 修复（Python 原型单独跑）即复现同一错误，
与 builtin-load 手术无关（原始版本先死在更早的 loop-merge 错误上、掩盖了它）。
修复：shim 手术 `spirv_fix_interface_vars`（管道最后一步）：收集 UniformConstant 变量，
按调用图求每个入口点可达函数体内引用的 id，未列出的**追加进 OpEntryPoint interface**
（同步 patch 指令头 word count——漏了会报 "Invalid instruction word count: 0"；追加 id
按升序排序以与 Python 原型逐字节一致）。不新建 id、bound 不变。
**验证**：prog_028 走完整管道 → interface repair applied(1 id, 7436→7440)、
**BuildProgram rc=0**，C 输出与 Python 链（builtin-load→loop-merge→interface）
**逐字节 IDENTICAL**。**engine-test12 运行中**。
遗留：退出清理堆损坏 abort（`corrupted size vs. prev_size`，rusticl flush 丢 Event 时
glibc 检出，test8~11 每次都在）——若 test12 生成成功后才 abort，则功能已通、单独修。

**engine-test12 与第 14 修复（libclc flush_denormal 恒等定义）**：
test12：interface 修复生效（prog_028 构建通过）、**rms_rows 内核也启动 rc=0**；新失败点
prog_034（rope kernel）构建 rc=-11：`Internal compilation error: nir_shader not fully linked`。
排查：结构上 prog_034 与能编译的 prog_026 完全同型（entry %148 调包装函数、类型/参数一一
对应、唯一 OpFunctionCall 目标有函数体），原始 SPIR-V 无 shim 同样失败 → 非手术问题。
给 mesa 的 `nir_shader_fully_linked`（src/compiler/nir/nir_functions.c）加 UCT 诊断打印
（未解析函数名）→ 增量重编安装 → 实测：
`UCT: fully_linked: UNRESOLVED function '_Z37__clc_flush_denormal_if_not_supportedf'`。
**根因**：prog_034 用了 OpenCL.std 的 `pow`/`log`/`sin`/`cos`（vtn 按名 REMAP 成 libclc 函数
调用，prog_026 只用原生 `mad` 所以没事）；libclc 里这些数学函数的实现调用
`__clc_flush_denormal_if_not_supportedf`，而**上游 libclc blob 里该函数只是 Import 声明、
无函数体**（正是之前记录的 3 个地雷之一），`nir_link_shader_functions(libclc)` 按名链接不到
→ 未解析 → fully_linked=false。RX 580 支持 fp32 denormal → 该 helper 语义应为**恒等函数**。
修复：手写 SPIR-V asm（usm-shim/flush_denormal_identity.spvasm：Physical64/OpenCL +
Addresses/Linkage/Kernel 能力，OpTypeFunction %float %float，OpReturnValue 参数）→ 编出
spirv-as（cmake --build --target spirv-as）→ 与原合并 blob 一起
`spirv-link --create-library --allow-partial-linkage --use-highest-version` 重新合并 →
spirv-val 通过（剩余 2 个 Import 是 builtin 变量 __spirv_BuiltInWorkgroupSize /
__spirv_BuiltInLocalInvocationId，正常）→ 安装到 /usr/lib/clc/spirv64-mesa3d-.spv
（备份 usm-shim/spirv64-mesa3d-.spv.pre-flushdenorm-backup）。**实测 prog_034
BuildProgram rc=0**。**engine-test13 运行中**。
（注意：mesa 源码里的 `nir_shader_fully_linked` 诊断打印是临时诊断，已装进当前 debug 库。）

**engine-test13 与第 15 修复（1024 内核白名单扩展）**：
test13：libclc 修复生效——prog_034（rope）及其后全部程序编译通过，**日志冲到 6516 行**
（此前 2433 行）。新失败：`qsa_block_topk` 的 `block_topk_reg_kernel_6ae5f0`
（lws=[1024,1,1], gws=[4096,1,1]）→ rusticl enqueue 校验 1024>512 → rc=-54 →
"Non-uniform work-groups..."（KGWI 覆盖把它报成 1024，DPC++ 无法组 "cannot exceed" 消息）。
同类问题 = 另一个 1024 线程内核，需加白名单。**主动扫描引擎源码**（正则找
`parallel_for<dpct_kernel_name<...>>` 且 local range 为 (1,1,1024)/(1,1,TK_T=1024)）
得 **17 个候选**，逐一核对均为单 launch 点、无混合 lws（固定 1024 安全）：
rms_rep_kernel_{dde36c,9b5d94,e4e0bd}、block_topk_reg_kernel_{6ae5f0,10a848}、
block_topk_wide_kernel_5162c4、coupled_penalize_kernel_6ca8a2、
doorbell_publish_{,res_,value_}kernel_*、ident_hits_kernel_287489、norm_127936、
norm_grouped_927e80、row_top_prob_kernel_6adbe2、sampler_kernel_ebb5aa、
sampler_one_block_kernel_79fa88、weighted_rms_norm_9382c8。
全部加入 shim 默认白名单（`SHIM_FIXED_WGS_KERNELS` 可覆盖）。**engine-test14 运行中**。

**engine-test14 与第 16 修复（sub-buffer 对齐校验放宽到 4 字节）**：
test14：白名单扩至 17 个内核后，`block_topk_reg_kernel` 通过，继续推进到
`launch_percell`（QSA attention）——新失败：shim 指针参数 sub-buffer 创建失败
`subbuffer FAIL off=182761024 err=-13`（CL_MISALIGNED_SUB_BUFFER_OFFSET）。off=0xAE44440
= 64 对齐但非 128 对齐。查 rusticl：对齐要求 = `Device::mem_base_addr_align_bytes()`
（api/memory.rs create_sub_buffer 校验），值 `size_of::<[u64;16]>()=128` 只是 **CL 规范
最低值**，注释明说 "Sub-buffers are simply offsets internally, so no additional hardware
alignment is needed"（实现即 `parent.address + offset`、`Allocation::new_sub(..., offset)`，
纯字节 offset）。修复：mesa 里把 create_sub_buffer 的校验放宽到 **4 字节（dword）对齐**
（CL_DEVICE_MEM_BASE_ADDR_ALIGN 报告值不变），增量重编安装。**engine-test15 运行中**。

**engine-test15/16 里程碑：prefill 首次完整跑通；eager 模式（第 17 步）**：
- test15：sub-buffer 对齐修复生效后，**引擎首次完整跑完 4 token prefill**：
  `prefill 4 tokens in 1 chunks, 5051.2 ms (0.8 tok/s); experts streamed 320 (320 by DMA...)`
  （23155 行日志）。随后 `--spec` 分支报 `--spec needs the device residency table
  (--expert-profile, --expert-cache and the token graph)` → 引擎返回 2；清理时又见
  `double free or corruption (!prev)` abort（rusticl Queue::flush 里 drop Weak<Event>
  → glibc 检出堆损坏，test8~11/15 同址同栈；core.strata.862808 已分析，待单独修）。
- 根因：驻留表 thits.d_res 仅在 `graph_hits = hit_fn && !profile.empty() && !no_pool`
  时建立 → 需要 `--expert-profile <profile.bin>` + `--expert-cache auto`（对照生产
  P4 配置 /home/hadoop/.local/share/zhongyitang/runtime/strata-strata-qwen4-35b-a3b.json）。
  run-test.sh 补上这两个参数（profile 文件 81944B 存在）。
- test16（带 profile+cache）：**专家缓存生效**——prefill 1.0 tok/s，
  `resident 320, streamed 0`（之前 streamed 320）；退出干净（无 abort）。新失败：
  `strata generate: warm-up capture: verify: begin capture failed`（exit 1）。
  源码：Verifier::capture → dpct::experimental::begin_recording（SYCL command_graph
  capture 在 OpenCL 后端不可用）→ 但引擎有 SYCL 端口专用 eager 路径：
  `verify_eager_on() = getenv("STRATA_VERIFY_EAGER") || sycl_no_graph_on()`
  （verify.cpp:92-97，`STRATA_SYCL_NO_GRAPH=1`；注释 "SYCL port: no graph, run() replays
  the body"），generate.cpp:6433 也用 STRATA_SYCL_NO_GRAPH 跳过 session graph capture。
  run-test.sh 加 `export STRATA_SYCL_NO_GRAPH=1`。**engine-test17 运行中**。

**engine-test17 与第 18、19 修复（Intel cache-control 元数据 + system-scope fence）**：
test17（eager 模式生效，verify 窗口开始跑）：新失败在 prog_059（verify 窗口内核）
构建 rc=-11，spirv-val：`ID '70' decorated with CacheControlStoreINTEL multiple times
is not allowed`。原因为 dpclang 原生：每个指针参数被装饰两条 CacheControlStoreINTEL
（cache level 0 和 2 各一条 UncachedINTEL）。spirv-tools 的 `AtMostOncePerId` 只豁免
UserSemantic/FuncParamAttr。**第 18 修复**（shim 手术 `spirv_dedup_cache_control`，管道
最前）：先只去重（删 11 条）→ 验证过了但 vtn 报 `spirv_to_nir failed`；
`RUSTICL_DEBUG=program` 打出真实 vtn 日志：
`SPIR-V parsing FAILED: Invalid memory scope (7820 bytes)` —— 定位到
`OpMemoryBarrier %uint_0 %uint_912`：**scope = 0 = CrossDevice**（引擎 `sys_store_mapped`
里 system 作用域 fence = CUDA `__threadfence_system`/SYCL `memory_scope::system`），
mesa `vtn_translate_scope` 只接受 Device/QueueFamily/Workgroup/Subgroup/Invocation/
ShaderCallKHR → fail。且 `SpvCapabilityCacheControlsINTEL` 不在 mesa
`implemented_capabilities` 表（vtn_fail_if）→ 所以手术同时**删除全部
CacheControlLoad/StoreINTEL 装饰(6442/6443)+该 Capability(6441)+SPV_INTEL_cache_controls
Extension**（mesa 完全未实现，纯提示；共删 24 条=22 装饰+cap+ext）。
**第 19 修复**（mesa 源码 patch `vtn_translate_scope`，spirv_to_nir.c）：加
`case SpvScopeCrossDevice: /* 单 GPU 上映射到最宽可用的 SCOPE_DEVICE */`；增量重编
（21 目标）安装。**验证**：prog_059 BuildProgram **rc=0**。**engine-test18 运行中**。

**engine-test18 与第 20 步（verify 窗口跑到 sampling，再补 1 个 1024 内核）**：
test18（cache-control 条带化 + CrossDevice→Device 映射后）：**34742 行**（此前 18268）。
verify 窗口（speculative decoding 验证）跑通，推进到 `sample_tokens` 的
**`sampler_greedy_kernel_5b2c3f`**（lws=[1024,1,1] → 又 -54）。该内核的 local 尺寸用
变量 `const int gthreads = 1024;`（之前扫描只认字面量 1024 所以漏了）。重写源码扫描器
（解析 `nd_range<3>(global, local)` 的 local 实参、代文件内常量求值；修掉 `sycl::` 前缀
和 eval 换行缩进两个坑）→ 精确命中 **19 个 local=1024 内核** = 原 17 + 
`sampler_greedy_kernel_5b2c3f` + 误命中的 `row_top_prob_split_kernel_9495b0`
（local = 1024/kTopBlocks = 128，**不加**）。白名单加入 sampler_greedy_kernel_5b2c3f
（共 18 个）。另注意：test18 末尾 -54 之后引擎错误退出时出现
`amdgpu: ... context is lost ... soft recovery` + abort——疑似失败清理路径的连带反应，
若 test19 成功推进则消失。**engine-test19 运行中**。

**engine-test19/20 与第 21 修复（host-mapped USM 页对齐 → 真 userptr 共享）+ 第 22 步（device-plan/no-host 配置）**：
test19/20：白名单生效，`sampler_greedy_kernel` 启动 rc=0；verify 窗口 1815 个内核 380ms 内
全部入队（warm-up capture 0ms，eager），随后 host 等 layer 0 的 ring 超时（20s）→ release
后 5s 仍不排空（RELEASE-NOT-DRAINED），`ext_oneapi_empty()` 持续 false；GPU 面包屑
（gpu_stamp）全零。**排查链**：窗口为 host-served 模式（cache 只装 10240 专家中的 1527，
非 all-resident；`STRATA_VERIFY_NO_HOST` 注释明说只适用 100% 常驻）。handshake 依赖
GPU↔host 的 host-mapped 内存可见性（门铃 ring/payload 与 flag）。
写探针（usm-shim/doorbell-test{,2,3}.cpp，dpclang `-fsycl` 编译）实测：
1. **doorbell-test2 最初：内核读到的不是 host 写的值**（读到堆旧字符串 "g cl"/"_khr"）→
   内核访问的是**VRAM 拷贝**不是共享内存！根因：rusticl 对 `CL_MEM_USE_HOST_PTR` 走
   `resource_from_user_memory`（radeonsi `si_buffer_from_user_memory` →
   `ws->buffer_from_ptr` → `ac_drm_create_bo_from_user_mem` → amdgpu userptr）——
   **amdgpu 要求 host 地址页对齐**，而 shim 的 `usm_alloc_hostlike` 只做到 64 字节对齐
   → userptr 失败 → rusticl 回落 create_buffer(VRAM)+buffer_subdata 拷贝。
   **第 21 修复**：shim host 分配对齐下限提高到 4096（页）。修后探针：内核读到
   `0xdeadbeef` ✓、`q.wait()` 后 `h[1]=0x11223344` ✓ —— 真共享 userptr。
2. **门铃运行中可见性**（doorbell-test3）：内核写 host 内存后 host sleep 500ms（不做任何
   CL 同步）仍读到 0；**只有 q.wait() 等同步点后写入才可见**（KMD 在 fence/同步时刷缓存）。
   → 引擎运行的 ring 轮询握手在本栈不可用（引擎注释也记录过："kernel's writes to
   host-mapped memory are not reliably visible while the graph runs"）。
3. **引擎自带 SYCL 端口路径**（verify.cpp 注释）：`STRATA_VERIFY_DEVICE_PLAN=1`（GPU 自己
   做驻留计划，全驻留组用 skip_ 跳过全部 host flag 等待）+ `STRATA_VERIFY_NO_HOST=1`
   （host 跳过逐层 ring 循环，`queue_wait_diag(cs_)` 等整窗）+ `STRATA_VERIFY_LEAN`（默认开：
   skip doorbell publish / 三个 flag waits / plan copy / PCIe-share / staging）。
   prefill 实测 320 个路由专家实例全驻留（streamed 0）→ 窗口路由应全命中。run-test.sh
   已加 `export STRATA_VERIFY_DEVICE_PLAN=1 STRATA_VERIFY_NO_HOST=1`。test21：引擎**拒绝**
   （`REFUSED: STRATA_VERIFY_NO_HOST=1 with the host expert arena (no --stream-experts):
   the VRAM cache holds 1527 of 10240 experts and nothing answers for the rest... Use
   --stream-experts (its pinned mirror is read by the device plan)`，generate.cpp 的
   arena_refuses_no_host 守卫，exit 2）。**第 22 步**：`--stream-experts` 把专家源从
   pageable arena 换成 pinned host mirror（host USM/页对齐→userptr），device plan 可直接
   读未驻留专家 → run-test.sh 加 `--stream-experts`。test22：mirror 装下 8070/8713 个
   缺失专家（10.41 GiB，16.9s），**缺 643 个 → REFUSED**（"raise STRATA_MIRROR_MIB or
   the free RAM"；默认 cap = MemAvailable - 4 GiB ≈ 10.4G，全镜像需 8713/8070 ×
   10.41 ≈ 11.24 GiB）。MemAvailable 实测 ~15.5 GB（生产进程仅 ~0.6 GB，大头是
   tmpfs/页缓存）→ 设 `STRATA_MIRROR_MIB=12000`（11.72 GiB，余量 ~4 GB）。
   test23：mirror 成功（8713/8713, 11.24 GiB, 18.4 s），但 prefill 只 launch 79 个内核就
   30 分钟超时，进程 CPU 100%。gdb 栈：主线程 `Prefill::run_impl` → `ExpertStager::wait(j)`
   自旋等 `ready[j]`；两个 `strata-stage` 线程卡在 `while (!buffer_free(b))`；GPU 空闲。
   根因（第 23 步）：`--stream-experts` 让**全部**专家走 Stager（job≥0；test15/16 无
   --stream-experts 走 `dma_direct` job=-1 不进 stager 所以成功）。stager 推进依赖
   `Stager::issued_one` 里的 `copy->fill<uint64_t>(done_seq + slot, seq)`（OpenCL 路径
   上 `is_copy_engine_queue(copy)==false` → 走 `clEnqueueMemFillINTEL` GPU fill 内核）写
   host-mapped 的 done_seq，host 线程轮询 `done_seq[b] >= want[b]`；而 GPU 写 host 内存
   在同步点之前对 host 不可见 → 死锁（`ple_done_seq` 同理）。
   **修复 #23（shim）**：`usm_fill_impl`（clEnqueueMemFillINTEL/clEnqueueMemsetINTEL）和
   `clEnqueueMemcpyINTEL_shim` 在目标 chunk `cd->hostbacked` 时，先 `WaitForEvents` +
   `Finish(q)`（保持与同队列先前 DMA 的顺序），再 CPU 侧 memset/memcpy，随后
   `EnqueueMarkerWithWaitList` 返回事件。
   test24：**ENGINE_EXIT=0 完整跑通**（prefill 7.0s，verify 5 轮×4 draft 接受 4/4，
   decode 2.17 tok/s）——但 output 全 0（`0 0 0 0 0 0 0 0`）、退出时 heap abort。
   test25（`--dump-logits --check-logits`）：native 路径（`native_pack`）跳过 session_loop，
   dump 空文件；verify 窗口 T=1 直接出 token 0。`sampler_parity` 全过（greedy/top_k/
   sampled 等 0 differ）→ 采样内核无罪。
   test26（`STRATA_VERIFY_DEBUG=1`）：窗口 40 层 R 全等 emb、mixed_/parts_/shared_ 全 0、
   router ids 0..7 weights 0.125（全零输入退化）→ 层首 fused_gr_read_multi 输出全零。
   内核级定位：`gr_multi_parity`、`bf16_gemv_parity`、`router_top10_parity`、
   `native_arithmetic_parity` 全过；`rope_parity` 报 `native_qsa_rms_norm_rope` WRONG；
   `native_multi_parity` 报 moe_combine k=9/10 失败。
   **根因 = 第 25 步**（重大）：dpclang/SYCL 把捕获的含指针结构体（PleWeights、
   NativePlePostopsBuffers、KvHostPools、GrMulti 等）作为 **ByVal Function 存储类
   内核参数按值**传入。结构体里的指针字段在 clSetKernelArg blob 中是原始 host VA，
   UR OpenCL adapter 只翻译顶层指针参数（clSetKernelArgMemPointerINTEL），对结构体
   内嵌指针不处理 → GPU 读到全 0（探针 structptr-test：struct{float* in;float* out;int n}
   写 0.0，直接指针参数正常 201/202.5/204；host/device 指针皆如此）。日志特征：受影响
   内核无任何 KERNEL-ARG-MEMPTR 日志（UR 只调 clSetKernelArg 传整个 blob）。
   **修复 #25（shim SPIR-V 手术 `spirv_fix_byval_struct_args`）**：分析 ByVal 结构体
   参数经 bitcast/PtrAccessChain 的常量字节偏移链，找出从结构体加载出的指针型 OpLoad，
   为每个 (函数, 来源参数, 偏移, 指针类型) 追加一个 `OpTypePointer CrossWorkgroup pointee`
   内核形参（沿调用链 E→F 传递，新 OpTypeFunction 去重），把该 OpLoad 原位替换为
   `OpPtrCastToGeneric %同类型 %新形参`；host 侧 `clSetKernelArg` 在该结构体 blob 上
   按偏移取 u64 → USM 注册表→cl_mem/subbuffer → R.SetKernelArg 绑定附加形参；
   clCreateKernel/Register 元数据；同文件 19/99 个程序受影响。
   **修复 #24（shim memcpy）**：上一版对 hostbacked 目标一律 CPU memcpy，源为 device USM
   （synthetic PROT_NONE VA）会 host SIGSEGV；改为 host→host 才 Finish+CPU memcpy，
   device→hostbacked 走 EnqueueReadBuffer（阻塞读回）。
   探针 structptr-test/-test2 全部通过（101/102.5/104；117/118.5；dres 1/2.5）。
   **第 26 步**：#25 首次接入 engine-test27 时 `native_qsa_indexer_append_batch` 报 rc=-52
   （CL_INVALID_KERNEL_ARGS）——结构体 xform 的 entry 名缓冲 192 字符截断了 >192 字符
   内核名，`clCreateKernel` 匹配元数据失败 → 扩到 512。
   **第 27 步**：test28 跑完窗口后 SIGILL 于 rusticl `Queue::flush`（退出清理）；根因 =
   shim `clMemBlockingFreeINTEL` 对 `g_queues[]` 里所有历史 queue 调 Finish，但从未在
   `clReleaseCommandQueue` 移除已释放 queue（悬垂句柄 UAF）。修：拦截
   `clReleaseCommandQueue` 先从 g_queues 移除再释放；队列即使 err==NULL 也登记。
   **第 28 步**：test29-33 输出仍全 0（logits 全精确 0；`STRATA_VERIFY_DEBUG` 显示 R/mixed
   已非零；`STRATA_LOGITS_DUMP` 证实 head_logits 全 0；`STRATA_HEAD_MIX_MULTI=0` 走
   `lm_head_mix/native` 路径则 head_mixed 正常且输出真实 token `96125`；关闭
   `STRATA_Q6_PLANAR=0` 仍全 0 → 锁定 multi-token head 的 `fused_gr_read_multi`
   调用）。test35/36 显示 head 调用时 `xn_/lo_/rs_` 都算对了，只有 `head_mixed_` 仍 0。
   **根因（第 29 步）**：UR OpenCL adapter 在**每次 kernel launch 前 RetainKernel、
   launch 后 ReleaseKernel**；我们的 `clReleaseKernel` 拦截器调用 `xker_del(kernel)`
   把 xform 元数据删了 → 每个内核只有**第一次 launch**设置附加形参，之后全部沿用第一次的
   stale cl_mem 参数（所以 head 的 gr_up 把结果写进上一次 launch 的 mixed_ 而不是
   head_mixed_；各层也在复用第一次 launch 的权重指针）。修：xker_del/xprog_del 不再调用
   （注册表只增不删；名字匹配保证安全）。
   **结果（engine-test37/38）**：
   - logits 正常（min≈-6.3 max≈12.1 std≈1.3，非有限 0，top: token 5）
   - **output : 5 5 5 5**；`STRATA_HEAD_MIX_MULTI=0` 与 multi-token head 两条独立路径
     输出完全一致（此前 test34 的 96125 是旧 stale 参数污染的产物）
   - decode 1.21–1.27 tok/s（prefill 0.58 tok/s），**ENGINE_EXIT=0**，无 SIGILL/abort
   - `verify.cpp` 加了几处仅 `STRATA_VERIFY_DEBUG` 下生效的 head 调试打印
     （head branch / xn/lo/rs / head_mixed / xq_ / head_logits）。
   **最终冒烟 engine-test39（MAXNEW=8）**：`output : 5 5 5 5 5 5 5 5`，
   decode 8 tokens 4085.5 ms → **1.96 tok/s**（prefill 0.59 tok/s），**ENGINE_EXIT=0**。
   至此 RX 580 2048SP OpenCL/SYCL 路线端到端生成跑通。
   遗留（非本模型主路径阻塞）：`rope_parity` 的 `native_qsa_rms_norm_rope` 与两步参考
   逐 bit 比较有 ~10% 1-ulp 差异（融合 vs 两步舍入）；`native_multi_parity`
   moe_combine k=9/10 差异（本模型 k=8）；`mmvq_kreg_parity` 编译失败（build log 空）。

## 测试命令（全部 workaround 已固化）
```
cd /home/hadoop/RX580
STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 \
LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so SHIM_VERBOSE=1 \
bash run-test.sh
```
（可选 `SHIM_SPIRV_DUMP=<dir>` 导出每个程序的 SPIR-V 供离线分析）

## 已修复阻塞（详见 shim.cpp 内注释）
1. Intel 专有编译选项 → shim 拦截 clBuildProgram，-43 时剥 token 重试
2. atomic64 aspect（Polaris10 不上报）→ STRATA_ARENA_ALIAS_CHECK=0
3. fill 未对齐（clCreateSubBuffer 要 256B 对齐）→ STRATA_CHUNKED_FILL=0
4. OpPhi 重复前驱（dpclang 6.2 bug，OpPhi 操作码=245）→ shim 去重
5. 未使用 import llvm.bswap.i16 空壳 → shim 剥离未被调用的函数 import
6. **CrossWorkgroup 带初始值（根因）** → shim 的 UniformConstant 手术（下节）
7. dpclang-6 遗留 `__devicelib_*INTEL` 未解析 import → shim 的 devicelib 内联手术（仅
   prog_004 的 ConvertBF16ToFINTEL，2 调用点）
8. Intel 专有选项在 clCompileProgram(-66)/clLinkProgram(-67) 路径 → 共用剥离+重试（prog_004 专用路径）
9. UR adapter 以 9 参形态调 clLinkProgram（结果码局部变量落在 event 槽、errcode_ret=栈垃圾）
   → shim 用本地 errcode + 按 adapter 语义回写 event 槽；clCompileProgram 给 rusticl 传 event=NULL
10. DPCT 枚举错位 + 未注册指针抛异常 + 小分配对齐 → shim 的 GetMemAllocInfo 返 DPCT 版类型值
    （host=0x4198/device=0x4199/shared=0x4196/unknown=0x4197）、未注册返 unknown、对齐 round-up+64 下限
11. rusticl kernel 级 CL_KERNEL_WORK_GROUP_SIZE 假值 512（硬件实为 1024）→ shim 拦截 0x11B0
    抬到设备最大值（只升不降），放行引擎的 1024 线程 work-group

## 手术设计（shim.cpp: spirv_uniform_const_tables；原型 to_uniform_const2.py）
- 11 个表变量：sc 5→0，指针类型改指新建的 OpTypePointer(sc=0, 同 pointee) 克隆
- 17 条表访问链：结果类型重映射到新 sc=0 类型。旧 sc=5 结果类型 0x1dab/0x1dac 与 111 条
  内核参数访问链共享，不能就地翻转；17 条链的结果各只被一条 OpLoad 消费、无二级链，安全
- 新 id 取自模块头 id bound 之下的"空洞"（从未作为任何字出现的值）；prog_001 bound=10734，
  空洞 62 个，用了 12 个（11 表克隆去重后 10 + 2 种 pointee）
- 新类型声明插在最后一个 OpTypePointer 之后；开关 SHIM_UC_TABLES=0 可关

## 解析器身份与源码（已获取）
- "Invalid instruction .../ID bound" 报错来自 **SPIRV-Tools**（rusticl 静态链接；mesa 树、
  libopencl-clang 里都没有）。spirv-tools 2026.1（resolute apt 候选版）源码：
  `/home/hadoop/RX580/deb-src/spirv-tools-src/KhronosGroup-SPIRV-Tools-fbe4f3a/`
- 关键规则：source/val/validate_instruction.cpp:348 LimitCheckIdBound（结果 id 必须 < 头部
  bound，bound 来自二进制头部第 4 字）；source/binary.cpp:347 语法驱动解析（LiteralString
  遇 NUL 截断——改坏字符串字面量会报 "expected no more operands"）
- vtn 侧：UniformConstant+常量初始值对 OpenCL 合法（vtn_variables.c:2381）；CrossWorkgroup 拒绝

## 环境修复（2026-12-17）
- 重启后 /dev/dri 权限丢失 → chmod a+rw + /etc/udev/rules.d/99-render.rules（renderD* 0666）
  + usermod -aG render,video hadoop
- swap 扩容：/swap.img 4G + /home/hadoop/swapfile 8G + swapfile2 6G = 18G（怪物内核构建用）
- 生产正常：8080/8731 监听，zyt server + strata-vision 在跑，P4 qwen4 未动

## 离线工具链
- fixspv.py（dedup+strip+诊断替换）、buildspv.c→buildspv（离线编译 .spv）、
  to_uniform_const2.py（手术原型，argv[3]=bound）

## 关键文件
- shim：usm-shim/shim.cpp（+ shim.map, shim.so.prev=手术前备份）
- SPIR-V：spirv-dump/{prog_001,fixed,uc2}.spv；构建日志：usm-shim/uc2-build.log
- 引擎：Strata-main/engine/build-sycl/strata（q4_lite 几何，已构建）

## 环境（勿动生产）
- ONEAPI_DEVICE_SELECTOR=opencl:gpu  RUSTICL_ENABLE=radeonsi
- SYCL_CACHE_DIR=/home/hadoop/RX580/sycl-cache
- rusticl 26.2.4 / dpclang 6.2.0 / RX 580 2048SP (polaris10) / 内核 7.0.0-48
- 生产：P4 单卡 qwen4 + 8080 网关 + zyt-watchdog（保持原状）

## 第 30 步（关键修复）：prefill GDN 门控投影在 wave64 上算错（`strata_bf16_det::gemm`）
- 现象：本地模型对任意 prompt 都只输出泛化的英文/中文（如用户问“介绍北京”却输出“The question 'What is the average of 15 and 25?'...”；原始 prompt `The capital of France is` 只接最后一个词），但 prefill 状态哈希随 prompt 变化、各独立内核 parity 多数通过。
- 根因：`sycl/src/prefill/gemm.dp.cpp` 的 `strata_bf16_det::gemm`（prefill 的 `Gemm::bf16` 对 **N ≤ 64 的瘦矩阵**默认走它，包括 GDN 的 `ssm_alpha`/`ssm_beta` 投影，N=32/64）按 Intel 16-lane subgroup×4 编写：
  - work-group = `kSgPerWg(4) * kLanes(16) = 64` 线程；
  - `id = group*kSgPerWg + sg.get_group_linear_id()`，`lane = sg.get_local_linear_id()`；
  - RX 580 OpenCL/SYCL 后端 subgroup=64：work-group 只有 1 个 subgroup，`get_group_linear_id()` 恒 0（每 4 个输出块只算 1 个，其余 3/4 输出未初始化），且 64 个 lane 按步长 16 重叠累加 4 次；
  - 结果 GDN 的 gate/beta 投影大面积未初始化/错误 → GDN 状态与 prompt 上下文损坏；未初始化内存也解释了此前 logits 偶发分歧（test121/131/137）。
  - 另外 `gdn_parity` 的 `prefill_case` 在非 Intel GPU 直接 skip（needs vendor 0x8086 + sub-groups 16/32），所以这条 prefill 路径在 RX 580 上从未被参考校验。
- 修复：在 `strata_bf16_det::gemm` 中不再依赖硬件 subgroup 大小：
  - `tid = it.get_local_linear_id()`，`lane = tid % kLanes`，`sgid = tid / kLanes`；
  - 归约改用 `dpct::experimental::permute_sub_group_by_xor(..., logical_sub_group_size=16)`（wave64 下按每 16 个物理 lane 分区，正确）。
- 验证（修复后，`--kv q4_0 STRATA_HC_Q8=1`）：
  - 英文对话 prompt “The capital of France is” 首 token 分布与生产 CUDA 几乎一致：The -0.025 vs -0.06、Paris 第二、France/That/** 顺序一致；输出 `The capital of France is **Paris**.`
  - 中文正式对话（生产同款 30-token template，reasoning off，MAXNEW=36）
    - RX 580 run1：`北京是中国的首都，一座将千年古都的厚重底蕴与现代都市的蓬勃活力完美交融的城市，承载着中华文明的精髓与无数人的梦想。<|im_end|>`
    - RX 580 run2：`北京是中国的首都，一座将千年古都的厚重底蕴与现代都市的蓬勃活力完美交融的城市，承载着中华文明的精髓与大国气象。<|im_end|>`（与生产 CUDA 该次回复逐字相同；前 26 token 两次完全相同，最后短语在不同数值路径下变化；生产 CUDA 在 temperature=0 下也出现过"大国气象"/"无限可能"两种结尾）
    - 生产 CUDA 参考：`北京是中国的首都，一座将千年古都的厚重底蕴与现代都市的蓬勃活力完美交融的城市，承载着中华文明的精髓与大国气象。`
  - 速度（RX 580，cache=6031 slots/4 chunks 配置）：prefill 29 tokens 7.83–8.08 s（3.59–3.71 tok/s），TTFT 9.17–9.94 s；decode 36 tokens 42.49–43.64 s（0.82–0.85 tok/s）；启动 profile fill 33.8 s + mirror 5.43 GiB 8.8 s。生产 P4 CUDA 当前约 4.2 tok/s prefill、4.5–8.4 tok/s decode。

## 第 31 步：host mirror 页表 revalidate 与显存 cache 拆分实验
- host mirror（USE_HOST_PTR 的 512 MiB chunk）被 GPU 通过 raw VA 读取，页表可能失效；shim 新增 `strata_shim_revalidate_host_chunks(min_bytes)`：
  - 每 32 个 chunk 组成一批，绑定到内嵌的 32 指针 probe kernel（`probe32.spv`，对每个 chunk 实际 load 首字节，保证 NIR live，经 `R.EnqueueNDRangeKernel` 排在主窗口 in-order 队列上）；
  - 只处理通过 `strata_shim_usm_device_ptr` 登记过 raw VA 的 hostbacked chunk（`chunk_t.alias`），不误触其他 host 缓冲；
  - `verify.cpp` 在 `grouped()` 前每 8 层调用一次（`revalidate_host_mirror()`，min_bytes=1 MiB），并移除实验性 `g_dbgX` 抓取；`STRATA_VERIFY_DEBUG` 打印仍保留（默认关闭）。
- 显存 cache 实验（默认关闭，需显式开环境变量）：
  - `SHIM_MAX_ALLOC_GIB=16` 抬高引擎看到的单次分配上限；`EXPERT_CACHE=4900` 得到 6031 slots / 7.78 GiB，被 shim 拆成 4 个 2040 MiB 连续 GPU VA chunk（`DEVCHUNK contiguous=1`），运行正常；mirror 降至 5.43 GiB（11 个 512 MiB host chunk）。
  - 注意：引擎已有 VRAM 分配后，16 GiB GPU VA 以下的连续空间约 8.1 GiB；7 个 chunk（13.2 GiB，全 10240 experts）第 7 个会跳到 `0x800000000`，kernel 内 `cache_base + offset` 跨 chunk 读错（test140 输出错误 `\n`）。因此拆分分配要求所有 chunk 连续；4 chunk 以内安全。默认不设该环境变量时仍走原来的 auto cache 1527 slots / 11.24 GiB mirror（可正常工作，但占更多主机 RAM、prefill 约 2.2–2.9 tok/s）。
  - 最终中文测试使用：`SHIM_MAX_ALLOC_GIB=16 EXPERT_CACHE=4900`。

## 第 32 步：仍存在的已知问题（当前短上下文对话不受影响）
- `block_topk_wide_kernel`/`qsa_verify_batch_parity`：宽选择 kernel 在 wave64 下有 `0x1 << get_local_linear_id()` / 跨 64-lane 归约等问题，`qsa_verify_batch_parity`（max_blocks=50002）selection 不一致；引擎当前 max_context=4096 的 decode `max_blocks≈1026` 走 `block_topk_reg_kernel`，且 prompt/decode 在 n_kv ≤ 2051 时 selection 是恒等映射，所以本次测试未触发；上下文超过 ~2048 cells 的 QSA 选择仍需后续修复/验证。
- `gdn_parity` 的 `prefill_case` 仅 Intel 运行（variant 6 限制导致的整段 skip），prefill GDN 目前靠端到端 + 生产 oracle 验证；`strata_bf16_det::bmg_gdn_projection` 与 `bmg_conv_normalize` 同样按 16-lane subgroup 编写，但只在 Intel Battlemage/Level Zero 路径启用（RX 580 不触发）。
- `mmvq_kreg_parity` Q4_K 仍疑似测试 harness raw pointer；`rope_parity` 融合 vs 两步约 10% 1-ulp；`qsa_verify_batch_parity` 的 `one`/multi 路径仍有最大 ~0.1 差异；`qsa_parity` 在 SYCL graph 下崩溃（eager 模式可用）。

## 最终运行命令（RX 580 / 当前已验证）
```
cd /home/hadoop/RX580
IDS=$(cat /tmp/opencode/chat_off_ids.txt)   # 30-token: system Reasoning effort is set to off + 你好，请用一句话介绍北京。
SHIM_UNBUF_STDOUT=1 MAXNEW=36 TOKENS="$IDS" STRATA_SH_STREAM=0 STRATA_HC_Q8=1 \
STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 \
LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so \
SHIM_MAX_ALLOC_GIB=16 EXPERT_CACHE=4900 \
bash run-test.sh --kv q4_0
```
重建命令：
- shim: `g++ -shared -fPIC -O2 -o usm-shim/shim.so usm-shim/shim.cpp -ldl -lpthread -Wl,--version-script=usm-shim/shim.map`
- engine: `ninja -C build-sycl strata -j8`（在 `Strata-main/engine`）

## 第 33 步（提速）：CLI 解码窗口 / shim subbuffer 缓存 / host mirror 进显存
### 1. CLI 无 drafter 时每轮仍按 spec 宽度验证（白算 2×）
- `sycl/src/program/generate.cpp` CLI 解码循环原来是 `int T = S_mtp;`，没有 MTP/DFlash2 时 `draft_on=false`，但仍按 `spec=2`（suffix drafter 默认还会把 spec 抬到 4）每轮验证 2-4 个 token，其中 draft 是 0 / 永不接受；serve 循环本来就是 `draft_on ? S_mtp : 1`。
- 修复：CLI 改为 `int T = draft_on ? S_mtp : 1;`。`run-test.sh` 默认加 `--suffix-draft 0`，避免无意义 suffix lookup 窗口（实测每次对话会触发 1 次 T3 窗口）。

### 2. shim `subview_for` 256 项缓存溢出（host 开销大头）
- `usm-shim/shim.cpp` 的 subbuffer 视图缓存原来只有 256 项线性表，prompt 之后表满，之后每个带内偏移的指针参数都 `clCreateSubBuffer` 且不释放；一次 36-token 运行泄漏 34,575 个 cl_mem。
- 改为 2^17 项开放寻址哈希缓存（key=(parent cl_mem, offset)，所有调用者持 `g_mu`）。一次运行新创建从 34,575 降到 7,006（均为首次出现）。
- 效果（kprof/SHIM_PROF 观测）：decode enqueue 从每窗 ~300ms 降到 ~12ms；并且之前 host mirror 裸 GPU VA 必须每 ≤16 层 revalidate 才能正确的现象也大幅改善（泄漏的 cl_mem/subview 会扰动 rusticl/amdgpu 对 hostbacked BO 的映射）。

### 3. host mirror revalidate 开销与显存利用
- 实测每窗口 `strata_shim_revalidate_host_chunks`（绑定 pinned host mirror slab 给 probe kernel / CopyBuffer）成本约 **18ms / 512MiB slab**（与总字节成正比，不是 chunk 数：1024MiB chunk 6 个与 512MiB chunk 11 个总成本相同），11 个 slab 一窗 ~200ms。
- 显卡实际有 16GiB 显存（mem_info_vram_total=17179869184），cache 4 个连续 chunk（6031 slots，7.78GiB）+ 权重后只剩约 4.4GiB。
- shim 新增 `SHIM_MIRROR_VRAM_MIB`：在引擎构建 mirror_table_d（`GgufExpertSource::device_alias`）时，把按热度排序的 mirror 最前 N 个 slab 用 `clCreateBuffer` 拷进 VRAM，并把该 chunk 的 device_alias 指向 VRAM 副本；后续 kernel 直接读 VRAM，revalidate 只绑定剩余 host slabs。
  - `3584`（7×512MiB=3.5GiB）：峰值显存 16.21GB/17.18GB（余 ~1GiB），剩余 4 个 host slab，revalidate ~65ms/窗；
  - `4096`（8 slabs=4GiB）：峰值 16.75GB/17.18GB（余仅 ~0.4GB），也可正确运行但余量偏小；
  - `3072`（6 slabs）：峰值 15.67GB，余量 1.4GiB。
- `run-test.sh` 默认设为 `3584`。
- 注意：`verify.cpp` 的 `STRATA_REVAL_EVERY` 默认改为 40（40 层模型 = 每窗口 layer 0 一次）；仍保留 8/16 等 env 覆盖。`STRATA_REVAL_EVERY=0` 时输出会与生产不一致（部分 expert 读不到/读到旧映射），必须保留每窗 revalidate。

### 4. 其他探针结论（未采用）
- `STRATA_EXP_MODE=8`（fused GU+SwiGLU+q8_1）：本几何下输出错误且更慢，不采用。
- `STRATA_Q6_PLANAR=0`：head 输出错误，不采用（planar 路径必须保留）。
- `STRATA_IQ_DECODE_FAST=1`：输出正确但无可测提速。
- `STRATA_MMVQ_A2` 未改动（默认开）。
- kernel profile（decode，T=1）：每 token ~1171 个 kernel，GPU kernel sum ~240ms；大头：expert gate/up 53ms、down 32.5ms、Q6K wide 63ms、Q8_0 wide32 58.5ms、Q6 planar head 13ms、其余 ~20ms；host 侧在修复 subcache/VRAM mirror 后不再是瓶颈（enqueue ~12ms/窗）。

### 5. 最终实测（`run-test.sh` 默认值，36-token 中文 off prompt）
- 输出（两次最终复测逐 token 一致，与生产 CUDA 逐字一致）：
  `北京是中国的首都，一座将千年古都的厚重底蕴与现代都市的蓬勃活力完美交融的城市，承载着中华文明的精髓与大国气象。<|im_end|>`
- decode：36 tokens **18.7–19.3 s → 1.87–1.93 tok/s**（原 0.82–0.85 tok/s，约 2.2–2.3×）；短测 8 tokens 曾测得 2.12 tok/s；稳态单窗 ~420–480ms。
- prefill：29 tokens 8–12s 常见（受磁盘/page cache 与系统负载影响，曾测 8.0s / 3.63 tok/s；冷盘时可达 60s）；TTFT 典型 ~9s。
- 启动：profile fill ~28–34s + mirror ~9s + VRAM slab 拷贝 ~1–2s。
- 生产服务确认：P4 CUDA `strata-host` 正常、8080/8731 监听正常、`/v1/models` 返回 `qwen4-35b-a3b`。

### 最终运行命令
```
cd /home/hadoop/RX580
IDS=$(cat /tmp/opencode/chat_off_ids.txt)
SHIM_UNBUF_STDOUT=1 MAXNEW=36 TOKENS="$IDS" STRATA_SH_STREAM=0 STRATA_HC_Q8=1 \
STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 \
LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so \
bash run-test.sh --kv q4_0
```
（`run-test.sh` 已内置 `SHIM_MAX_ALLOC_GIB=16 EXPERT_CACHE=4900 SHIM_MIRROR_VRAM_MIB=3584 STRATA_REVAL_EVERY=40 --suffix-draft 0`。）

## 第 34 步：Q8_0 packed 解码布局（默认启用）+ split-chunk slot_va 修复 + MTP 可选启用
### 1. Q8_0 packed 解码 kernel（`STRATA_Q8_PACKED=1`，`run-test.sh` 默认）
- `native_mmvq` 新增 Q8_0 packed 布局与 kernel（`native_q8_0_packed_kernel<NCOLS>`，lane 划分/累加顺序/XOR butterfly 与 `native_mmvq_wide32_kernel<Wide32Q8>` 完全一致，只把 GGUF 34B block 改读对齐 int4 qs plane + fp16 d plane；1–8 cols）。
- `native_dense` 在 `STRATA_Q8_PACKED=1` 时把 50 个可打包 Q8_0 矩阵（1024<=n_in<=4096, n_out>=2048）在宿主打包后**延迟到所有原始 dense/hc_q8 分配完成再上传**，占 +510.0 MiB 显存；`mmvq_bench` 在 4096x2048 / 2048x8192、1/2/3/4 cols 与 wide32 **bitwise EQUAL**。
- MTP draft dense 的 4 个 q8_0 矩阵也可就地打包（+34MiB），但实测使 draft acceptance 从 12/15 (80%) 掉到 6/27 (22%)，拖慢 MTP，已移除该实验代码，draft 保持 GGUF 布局。

### 2. split device arena 非连续 GPU VA 修复（正确性关键）
- shim 把大分配切成 <=2040MiB chunks；`resident_plan` 原来在 kernel 内用 `cache_base + slot_off[slot]`，当 chunk 跨 GPU VA 边界（如第 3 chunk 落到 0x800000000）时会算错 expert 指针，表现为 Q8_PACKED 第 9 token 分歧或输出 `0 0`。
- 修复：`verify.cpp` 用 shim `strata_shim_usm_device_ptr` 计算每个 cache slot 的绝对 GPU VA 表 `slot_va_d_` 上传；`resident_plan_kernel` 优先用 `slot_va[slot]`；`resident_plan()` 新增默认 `slot_va = nullptr` 参数并更新 `verify_kernels.hpp` 声明与调用。dummy 510MiB 非连续分配测试与 Q8_PACKED 输出均恢复 golden。

### 3. 性能与验证（非 MTP，默认配置）
- 36-token 中文 off prompt（`run-test.sh` 默认：`EXPERT_CACHE=4900`, `SHIM_MIRROR_VRAM_MIB=3584`, `STRATA_REVAL_EVERY=40`, `STRATA_Q8_PACKED=1`, `--suffix-draft 0`）：
  - 输出与 golden 逐 token 一致（36/36），decode **14583–14974 ms → 2.40–2.47 tok/s**；prefill 11.8 s (2.4–2.6 tok/s)，TTFT ~13 s。
  - 同脚本 A/B（12 tokens）：base 6187.0 ms/1.94 tok/s → Q8_PACKED 5446.3 ms/2.20 tok/s（**+12–14%**），均 golden。
  - 峰值显存采样：16,715,718,656 B（≈15.57 GiB，余 ~0.47 GiB）；`mem_info_vram_used` 仅统计当前进程/卡。
- 瓶颈定位（无 profiling，读 `/proc/<pid>/fdinfo` 的 `drm-engine-compute`）：decode 全程 GPU compute active 7946 ms / wall 14999 ms（**53.0% busy**）；即平均 ~220 ms GPU/token 对 ~416 ms wall/token。clean kprof kernel sum ~191 ms/flush（T=1 约 1333 kernels/token），剩余 ~130–145 µs/kernel 是 OpenCL/SYCL 逐 kernel 派发空隙（不是 host enqueue：host submit 仅 ~12 ms/window，`enq_total` 与 kprof launch 数一致）。后续若要把 decode 再提速，方向是合并小 kernel / 降低每 token kernel 数，而不是 host 端。
- `STRATA_WALLDBG`、`STRATA_DBG_MTPTIME`、`STRATA_Q8P_CHECK/FORCE_WIDE`、`STRATA_DUMMY_ALLOC_*` 调试代码已清理；`STRATA_REVAL_WIN_EVERY` 保留默认 1；`STRATA_Q6_KPLANAR` 默认关（+590MiB 显存收益仅 ~14–15ms/token，显存更紧张，不启用）；expert lane 开关保持默认（改 lane 会改归约顺序）。

### 4. MTP（可选，`run-test.sh` 用 `MTP_RT=...` 开启）
- `run-test.sh` 新增 `MTP_RT`：设为 `mtp-rt-compact` 路径时自动改用 `EXPERT_CACHE=3300`（4063 slots/5.24 GiB）、`SHIM_MIRROR_VRAM_MIB=4096`、`SPEC=4`、`--spec-min-p ${SPEC_MIN_P:-0}`，并保留 `STRATA_SYCL_NO_GRAPH=1`、`STRATA_Q8_PACKED=1`。默认不设 `MTP_RT` 时仍走非 MTP 的 4900/3584 配置。
- 实测（Q8_PACKED，draft 不打包）：
  - rep prompt 16 tokens：spec4 acceptance 12/15 (80%)，decode **6977.9 ms / 2.29 tok/s**，输出 golden 16/16；同配置非 MTP（cache3300/mirror4096）8336.0 ms/1.92 tok/s（MTP 快约 19%）。spec2 一次 7/8 (87.5%) 7220.8 ms/2.22 tok/s golden。
  - chat prompt 36 tokens：spec4 acceptance 13/66 (19.7%)，decode **23570.5 ms / 1.53 tok/s**，输出与 36-token golden **完全一致**；峰值显存采样 15,780,085,760 B（≈14.70 GiB）。低 acceptance 下比非 MTP 慢，所以默认不启用；可用 `SPEC_MIN_P=0.5` 缩短窗口（chat 8 tokens spec2 minp0.5: 6162 ms/1.30 tok/s，输出 golden）。
- 注意：在一次前序进程刚出现 `amdgpu: The CS has been rejected (-28)` 且首窗卡顿 25 s 的异常环境中，MTP spec2 末尾 3 token 曾异常；系统正常后同配置复跑及所有干净运行（rep spec2/spec4、chat spec2/spec4、chat 36-token）均与 golden 一致。MTP 如要长期常开建议再做多轮压力/一致性复测。

### 最终运行命令
```
cd /home/hadoop/RX580
IDS=$(cat /tmp/opencode/chat_off_ids.txt)
# 默认非 MTP（推荐，速度优先，已含 Q8_PACKED=1）
SHIM_UNBUF_STDOUT=1 MAXNEW=36 TOKENS="$IDS" STRATA_SH_STREAM=0 STRATA_HC_Q8=1 \
STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 \
LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so \
bash run-test.sh --kv q4_0
# 可选 MTP（自动切到 3300/4096/SPEC=4，可加 SPEC_MIN_P=0.5）
MTP_RT=/home/hadoop/RX580/mtp-rt-compact \
SHIM_UNBUF_STDOUT=1 MAXNEW=36 TOKENS="$IDS" STRATA_SH_STREAM=0 STRATA_HC_Q8=1 \
STRATA_ARENA_ALIAS_CHECK=0 STRATA_CHUNKED_FILL=0 \
LD_PRELOAD=/home/hadoop/RX580/usm-shim/shim.so \
bash run-test.sh --kv q4_0
```
（生产 P4 CUDA / 8080 / 8731 未改动，`/v1/models` 检查正常；zhongyitang 0.2.49 服务重启仍待用户定时机。）

## 第 35 步（大幅提速）：关闭默认的 OpenCL profiling queue
- 现象：第 34 步测到非 MTP decode 只有 ~53% GPU busy、每 token ~1333 kernels 有 ~130–145 µs/kernel 的派发空隙。进一步检查 `SHIM_REVAL_LOG` 发现主队列 `qprops=0x2`（`CL_QUEUE_PROFILING_ENABLE`）——即使没开 `STRATA_KPROF` 也一直启用了 profiling。
- 根因：`sycl/include/dpct/device.hpp` 在编译期 `#ifdef DPCT_PROFILING_ENABLED` 时给每个队列加 `sycl::property::queue::enable_profiling()`，而多数 `strata` 头文件都 `#define DPCT_PROFILING_ENABLED`。微基准（200 次 launch，同一 kernel）：非 profiling 队列 `41.6 µs/kernel`，profiling 队列 `89.6 µs/kernel`（内核本身 ~35µs，其余是事件/时间戳/队列开销）。
- 修复：`dpct/device.hpp` 的 `create_queue_impl` 只在 `STRATA_KPROF=1` 或显式 `STRATA_DPCT_PROFILING=1` 时创建 profiling 队列，默认创建普通 in-order 队列；`STRATA_KPROF=1` 的 kprof 路径保持原样。
- 实测（RX 580，`run-test.sh` 默认配置，Q8_PACKED=1）：
  - 非 MTP 12 tokens：`3459.1 ms / 3.47 tok/s`（修复前 5446.3 ms / 2.20 tok/s，**+57%**），输出 12/12 golden。
  - 非 MTP 36 tokens：`8766.9 ms / 4.11 tok/s`（修复前 14973.6 ms / 2.40 tok/s，**+71%**），输出 36/36 golden；prefill 9.2 s（3.15 tok/s），TTFT ~10.0 s。
  - GPU compute active：decode `6612.1 ms / wall 8778.1 ms` = **75.3% busy**（修复前 53.0%），约 184 ms GPU/token 对 244 ms wall/token；剩余 ~25% 约 45–60µs/launch 的派发空隙。
  - MTP 36 tokens（`MTP_RT=...`，spec4，acceptance 13/66 19.7%）：`14230.6 ms / 2.53 tok/s`（修复前 23570.5 ms / 1.53 tok/s，**+66%**），输出 36/36 golden；MTP 仍因低 acceptance 慢于非 MTP，保持可选。
- 备注：若要跑依赖 profiling queue 的调试计时（`STRATA_KPROF` 已自动启用；其他 stage timing 探针）可加 `STRATA_DPCT_PROFILING=1`；默认不启用。
- 最终日志：`final-logs/engine-final36-noprof.log`、`final-logs/engine-finalmtp36-noprof.log`。

## 第 36 步：Q6_K kernel 选择（A2/wide 默认关闭）+ 输出头关闭 planar
- 背景：第 35 步关闭默认 profiling 后，非 MTP 36-token 从 2.40 提到 4.11 tok/s。随后在 RX 580 上用 `mmvq_bench` 逐形状比较 Q6_K 的各条路径：
  - `2048x8192` 1 col：默认 wide+A2 1282.5 µs；`STRATA_MMVQ_A2=0`（wide 非对齐）386.7 µs；共享 kernel（`STRATA_MMVQ_WIDE=0`）294.3 µs；planar 522.4 µs。
  - `2048x4096` 1 col：667.8 µs / 205.1 µs / 154.0 µs / 304.6 µs。
  - 结论：在本卡（rusticl/RADV/gfx803）上 A2 对齐加载路径最慢，共享 kernel 最快；Intel 上调优的默认顺序不适用。
- 改动：
  - `native_mmvq.dp.cpp`：`q6k_a2()` 默认改关（`STRATA_MMVQ_A2=1` 才开）；`g_q6k_wide` 默认改关（`STRATA_MMVQ_WIDE=1` 才开）。`run-test.sh` 同步 `STRATA_MMVQ_A2=0 STRATA_MMVQ_WIDE=0`。
  - `run-test.sh`：`STRATA_Q6_PLANAR=0`（输出头不建 planar 副本；`STRATA_Q6_PLANAR=1` 恢复）。
- 验证（非 MTP，36 tokens，均为 golden 36/36）：
  - 仅 A2=0：8274.8 ms / 4.35 tok/s
  - A2=0 + wide=0：7573.9–8034.2 ms / 4.48–4.75 tok/s
  - 配对 A/B（各 2 次，planar 开 vs 关）：planar 开 7724.9/7820.4 ms（avg 7772.7）；关 7396.4/7761.6 ms（avg 7579.0，约 +2.5%），且省 417 MiB 显存。
  - planar 关 + `SHIM_MIRROR_VRAM_MIB=4096`：7322.7 ms / 4.92 tok/s（单次，仍在噪声内；非 MTP 默认保持 3584 以免挤压 MTP 余量）。
- 试过未采用：`STRATA_QFUSE=1` 输出错误；`STRATA_VERIFY_QDEDUP=1` golden 但更慢；`STRATA_GU_LANES=16`、`STRATA_DOWN_LANES=8`、`STRATA_Q6_PACKED=1` 配对比较均在 ±8% 噪声内；`SHIM_MIRROR_VRAM_MIB=4096`（planar 开）反而变慢。
- MTP：planar 关后 36 tokens 13100.7 ms / 2.75 tok/s，但输出仍与 golden 在第 9 token 后分歧。MTP 的 T=4 批量窗口数值与 T=1 不同，且 acceptance 随运行变化（同一脚本 13.3%–80%），所以 MTP 输出不可复现；保持实验性可选，默认不开。
- 注意：第 32/33 步“planar 路径必须保留”的结论是在 slot_va 修复前得到的；现在 planar 关已多次 golden。

## 第 37 步：继续挖掘（全部为实测后排除，除第 36 步已采用的默认项）
- 干净的 kernel profile（新默认，T=1，4 flushes）：kernel sum 142.4 ms/flush，span 280.0 ms/flush（profiling 队列开销），真实 wall 约 223 ms/token → 真实 launch 空隙约 81 ms。大头：专家 gu 27.7 + down 20.2、fused_gr 25.8、输出头 planar 13.2（单 kernel，仅 31.6 GB/s）、Q6_K 60 次 12.6、wide32 12.6、Q8 packed 10.4、quantize 类共约 200 次。
- 实测排除（36 tokens，除非注明，输出均与 golden 对比）：
  - `STRATA_SH_STREAM=1`（共享专家独立队列）：8190.3 ms / 4.40 tok/s，golden，无收益。
  - `STRATA_FUSE_HEAD_GR=1`：8230.6 ms，但输出从第 3 token 起错误 → 端口上该融合不可用。
  - `STRATA_REVAL_WIN_EVERY=2/4`：7746.3 / 7692.1 ms，golden，但在噪声内无收益；`SHIM_REVAL_MODE=copy`：8454.2 ms 且第 23 token 起错误。保持每窗 revalidate（默认 1）。
  - `STRATA_IQ_DECODE_FAST=1`（gu type 18 有 fast 变体）：8318.2 / 8666.7 ms，两次均比基线慢 → 不用。
  - MTP draft Q8 in-place 打包（已写后删除的代码）：acceptance 80% → 22%，拖慢 MTP，已移除。
- 专家实际类型（native_experts.txt）：gu=18 (IQ3_XXS)、down=21 (IQ3_S)。`IqFast` 目前没有 23/IQ4_XS 的特化，down 21 也没有 fast 变体；再加新 fast decode 属于较大的数值 kernel 工作，收益预期只有个位数 ms。
- 当前默认（run-test.sh）：`STRATA_Q8_PACKED=1 STRATA_MMVQ_A2=0 STRATA_MMVQ_WIDE=0 STRATA_Q6_PLANAR=0`，`SHIM_MIRROR_VRAM_MIB=3584`，`EXPERT_CACHE=4900`，`STRATA_REVAL_EVERY=40`。
- 非 MTP 速度演进（36 tokens，均 golden）：2.40 tok/s（第 34 步）→ 4.11（关闭默认 profiling）→ 4.48–4.75（Q6_K A2/wide 关）→ 4.6–4.9（输出头 planar 关）。累计约 2×。
- 剩余可挖：launch 空隙约 81 ms/token，需要真正的 kernel 合并（quantize 链、gr 读、GDN 小步等）或更少参数结构；专家时间主要受 PCIe 读取非驻留专家限制（每层约 1 个 miss）；这些是大改，收益不确定。

## 第 38 步：MiniCPM5-15B-A2.5B RX 580 移植 — clvk fp64 解锁（2026-12-23）
- 背景：m5 runner（`m5-sycl/`，镜像 P4 `m5_cuda` 的独立 SYCL 路径）移植到 RX 580。内核的
  rmsnorm / attention softmax / router 按 CPU oracle 的顺序用 double 累加（bitwise 对齐），
  首次 smoke 即被拦：`rmsnorm: Required aspect fp64 is not supported on the device`。
- 根因：上游 clvk `src/device.hpp` 的 `supports_fp64()` 被硬编码 `return 0 && ...`
  （上游 TODO：clspv fp64 支持少）→ `CL_DEVICE_DOUBLE_FP_CONFIG`=0 → DPC++ 运行时
  （libsycl.so.8）按 aspect 检查直接拒绝含 double 的内核。但 radv/gfx803 实际暴露
  shaderFloat64=true（vulkaninfo 确认），且 m5 路径是纯 SPIR-V IL（CreateProgramWithIL），
  不经 clspv，clspv 的 fp64 限制不适用。
- 修复：`supports_fp64()` 改为 `return m_features.features.shaderFloat64;`，clvk 增量重建
  （ninja ~2 min；ICD json 指向 build 目录内 libOpenCL.so.0.1，原地生效）。
  备份：`/home/hadoop/RX580/persist/clvk-src/src/device.hpp.bak_fp64`。
- 注意：clvk 工具链与源码都在 /tmp（tmpfs，重启即无）→ 重启后需重建 clvk 并重新打此补丁。
- 验证：smoke（0,19301 → 48 tokens）前两个 GEN_IDS = 33, 354，与锚点 [33,354] 精确一致；
  naive 内核 decode 0.36 tok/s（正确性优先，性能优化见后续）。

## 第 39 步：MiniCPM5 RX 580 bitwise 路径 — P1/P2 双 48/48（2026-12-23）
- 背景：m5 RX580 移植（第 38 步）smoke 锚点 [33,354] 通过、P1 48/48 通过，但 **P2 在第 36
  token 翻转**（前 35 个一致）。诊断（m5_sycl_main 加 M5_DBG3 top5 + 插桩 oracle oracle_top5）：
  - 翻转点 oracle 的 top1-top2 margin = 4.1e-4（16693 vs 8987）；而 step 34 两条路径的 logit
    已偏差 ~0.02（token 轨迹仍一致——大 margin token 抗噪，小 margin 不抗）。
  - 放大器是**离散的 router top-16**：1-ULP 的 sigmoid 翻转改变选中的 expert 集合 → 整层 FFN
    偏差 ~0.01-0.1 → step 36 的 4e-4 平局被翻。结论："接近"不够，**必须 bitwise**。
- 设备数学画像（math_probe / 3 / 4 / 5，全部实测）：
  - float/double add/sub/mul/convert：IEEE 精确（400K/551K 点 0 偏差）——硬件 ALU  op。
  - uint64/整数/dequant/f16 转换：精确（risk_dequant 等先前已证）。
  - expf：≤1 ULP 但 ~10% 输入偏 1 ULP；cos/sin：~16% 偏 1 ULP；powf：bitwise。
  - **div：float 13.8% / double 15.1% 偏 1 ULP（合成近似）；sqrt：9-26% 偏**（glibc sqrtf =
    硬件 sqrtss 正确舍入，反汇编确认；设备 sqrtf 是近似 → rmsnorm scale 实测偏 2 ULP）。
  - FMA 两侧一致：golden oracle 用普通 g++ -O2（无 -march）→ baseline x86-64 无 FMA 指令集
    （objdump 0 条）；设备 -ffp-model=precise 无收缩（risk_dequant 的 gemv 串行累加已证
    bitwise）；host helper 内无 mul+add 配对。
- 修复（**host-assist bitwise 架构**，m5_sycl.cpp/hpp）：
  - 设备只保留已证精确的原语：add/sub/mul/convert/dequant/整数/串行累加（gemv、attention、
    combine、dequant 全部留在设备，顺序与 oracle 逐字一致）。
  - 所有 transcendental + div + sqrt 移到 host（glibc = oracle 同款库，代码逐字抄录）：
    softmax_scaled、silu、sigmoid（router + attn gate）、router routing（top-k/权重）、
    rmsnorm scale（1/sqrtf）。每层 D2H/H2D 握手（scores 64KB、attn/gate 各 16KB、router
    640B、ga/au 各 32KB、rms mean 4B）——**实测开销 ≈ 0**（decode 133.5s vs 改动前 133.2s）。
  - rope：load 时 host 用 glibc 建 cos/sin 表（oracle 的精确 theta 序列：pos × ts^j 连乘），
    设备读表旋转——零每 token 开销，bitwise。
  - m5_expf.hpp：设备侧 glibc expf 的 bitwise 移植（ARM 表算法，551K 点 0 偏差）——被
    host-assist 取代但保留，Phase B 如需把 expf 拉回设备热内核可直接用。
  - 前提：第 38 步的 clvk fp64 解锁（设备 double 累加是 rmsnorm/softmax bitwise 的基础）。
- 验证（同日，naive 内核，RX 580）：
  - smoke（0,19301→48tok）：前两个 GEN_IDS = 33, 354 = 锚点 ✓。注意 hi48.golden 是
    llama.cpp q8_1 golden（另一条数值路径，token 4 起偏差属预期噪声），不作门禁；
    门禁 = fp32 oracle（p1_m5/p2_m5）。
  - **P1: 48/48 == oracle ✓**（prefill 21tok 0.35 tok/s；decode 48tok 0.36 tok/s）
  - **P2: 48/48 == oracle ✓**（原 FAIL@36 已修复；prefill 4tok 0.35；decode 0.36 tok/s）
- 待办（Phase B 性能）：naive 内核 correctness-first（每输出一个 work-item、串行 dequant），
  decode 0.36 tok/s vs P4 ~17.5。方向：wave64-cooperative gemv + block-dequant scratch、
  内核融合、减少每 token ~440 次握手（shared memory 代替 memcpy 等）。

### 第 39 步附：P4 同日重验（双 GPU 报告数据，2026-12-23）
m5_p4（本会话未改动）同日重跑，作为报告的对照基准（CONTRIBUTING：同日运行）：
- smoke（0,19301→48tok）：前两个 GEN_IDS = 33, 354 = 锚点 ✓；prefill 18.62 tok/s，decode 18.50 tok/s。
- P1：48/48 == oracle ✓；prefill 21tok 18.68 tok/s，decode 48tok 18.22 tok/s。
- P2：48/48 == oracle ✓；prefill 4tok 18.78 tok/s，decode 48tok 18.35 tok/s。
- 对照：RX 580 naive 内核 P1/P2 亦双 48/48（见上），但 0.35/0.36 tok/s——正确性已锁定，
  性能（Phase B）待优化（~50× 差距，主因：串行 dequant gemv + 每输出一个 work-item）。

## 第 40 步：MiniCPM5 RX 580 Phase A 加速 — block-dequant hoist（2026-12-24）
- 背景：bitwise 路径（第 39 步）锁定正确性后，naive 内核 0.36 tok/s 太慢。M5_PROF profiling
  显示 dequant 内核占 ~90%：naive 每权重都重新解码 block 的 d/minv/scales（Q4_K 每权重
  ~25 ops 中 ~15 是冗余解码）。
- 关键决策：先试 coop（workgroup 协作归约）探针 → 仅 5.9x 且有 ~6e-3 重排序偏差（病态
  抵消数据上），正确性风险大；转做 block-dequant hoist → 更快且 bitwise 保持（零风险）。
- Hoist（q4k_block_dot / q6k_block_dot，m5_sycl.cpp）：每 block 的 d/minv/scales 解码一次进
  私有寄存器（单 work-item per column，无需 shared memory——本 DPC++ 版本 local accessor
  无法构造），然后 branchless nibble 数学逐权重 dequant。Q6_K 用 4-pass（q1-major，匹配
  oracle 的 dequant_block_q6k + gemv_col_q6k 的 y 索引顺序），d 解码一次。
  - Bitwise 验证：Q4_K hoist_test 0/32768、Q6_K q6k_test 0/8192（vs per-weight 参考）。
    同值同串行累加顺序 → oracle-exact 路径逐位保持。独立测速 Q4_K hoist 6.84x。
- 端到端验证（同日，RX 580，run_p1p2.sh，smoke 锚点 [33,354] 全程保持）：
  - Q4_K hoist：P1/P2 双 48/48 == oracle，decode 0.36 → 0.79 tok/s（2.2x）。
  - + Q6_K hoist：P1/P2 双 48/48 == oracle，prefill 0.97-0.98、decode 0.99 tok/s（2.75x）。
  - Profiling（10 步）：dequant 内核提速 2.7-5x（down_grouped 5.0x、gemv_q6k 3.9x、
    gu_dot_grouped 3.0x、gemv_q4k 2.85x、gu_dot 2.7x），TOTAL 2.83x。
- 新瓶颈格局（hoist 后 ~0.88s/token）：dequant 内核仍 ~71%（已 hoist，受串行累加链 +
  非合并内存访问限制——bitwise 保持的固有代价；down_grouped 实测 ~1.6 GB/s，远低于卡带宽
  ~200 GB/s → 非带宽绑定，是访问模式/串行链）；handshake 升至 ~19%（bitwise 路径的 host
  往返，现为最大单项之一）；gemv_f32(router，必须 bitwise 串行)/rope/attn 等轻量内核 ~13%。
- 下一步候选（Phase B 剩余）：(a) handshake 用 shared memory 替代 memcpy（安全，~8-10%）；
  (b) coop 并行化 continuous 内核（q/o/gate、expert gu/down、output head——router/k/v 保持
  bitwise 串行以钉住离散放大器），潜在 2-3x 但有 ~6e-3 重排序风险需重验 48/48；(c) 权重
  布局/合并访问优化。coop 探针（coop_probe.cpp）与 hoist 测试（hoist_test/q6k_test）留存。

## MiniCPM5 RX 580 后续优化交接
- 2026-12-24 的当前配置、已测 P1/P2/profile、未验证 Q4_K wave64 scale 解码候选，以及后续按风险/收益排序的实验计划，见 [`m5-sycl/OPTIMIZATION-PLAN.md`](m5-sycl/OPTIMIZATION-PLAN.md)。
- 接手时先读计划的「当前未验证源码改动」和「建议执行顺序」；不要把不完整的 `M5_PROF TOTAL` 当成完整 runner 时间。
