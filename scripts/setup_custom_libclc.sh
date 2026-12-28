#!/usr/bin/env bash
set -euo pipefail
RX=/home/hadoop/RX580
P=$RX/persist
TMP=$RX/persist/libclc
mkdir -p "$TMP"
LLVM_SPIRV=$P/clvk-build24b/llvm-spirv
LLVM_BIN=/usr/lib/llvm-24/bin
$LLVM_SPIRV -r /usr/lib/clc/spirv64-mesa3d-.spv -o "$TMP/mesa_libclc.bc"
$LLVM_BIN/llvm-dis "$TMP/mesa_libclc.bc" -o "$TMP/mesa_libclc_clean.ll"
sed -i 's/ noinline / /g' "$TMP/mesa_libclc_clean.ll"
$LLVM_BIN/llvm-as "$TMP/mesa_libclc_clean.ll" -o "$TMP/mesa_libclc_clean.bc"
$LLVM_SPIRV -r /usr/lib/clc/spirv-mesa3d-.spv -o "$TMP/mesa_libclc32.bc"
$LLVM_BIN/llvm-dis "$TMP/mesa_libclc32.bc" -o "$TMP/mesa_libclc32_clean.ll"
sed -i 's/ noinline / /g' "$TMP/mesa_libclc32_clean.ll"
$LLVM_BIN/llvm-as "$TMP/mesa_libclc32_clean.ll" -o "$TMP/mesa_libclc32_clean.bc"
python3 - <<PY
for src,dst in [('$TMP/mesa_libclc_clean.ll','$TMP/mesa_libclc_fma.ll'),('$TMP/mesa_libclc32_clean.ll','$TMP/mesa_libclc32_fma.ll')]:
    s=open(src).read()
    pat='define internal spir_func zeroext i1 @__clc_runtime_has_hw_fma32() #0 {\n  ret i1 false\n}'
    print(src, 'pat count', s.count(pat))
    s=s.replace(pat,'define internal spir_func zeroext i1 @__clc_runtime_has_hw_fma32() #0 {\n  ret i1 true\n}')
    open(dst,'w').write(s)
PY
$LLVM_BIN/llvm-as "$TMP/mesa_libclc_fma.ll" -o "$TMP/mesa_libclc_fma.bc"
$LLVM_BIN/llvm-as "$TMP/mesa_libclc32_fma.ll" -o "$TMP/mesa_libclc32_fma.bc"
python3 "$P/clspv-src/cmake/bake_file.py" --input-header-file="$TMP/mesa_libclc_fma.bc" --output-file="$P/clspv64_builtin_library_fma.h" --header-var=clspv64_builtin_library_data --header-size-var=clspv64_builtin_library_size
python3 "$P/clspv-src/cmake/bake_file.py" --input-header-file="$TMP/mesa_libclc32_fma.bc" --output-file="$P/clspv_builtin_library_fma.h" --header-var=clspv_builtin_library_data --header-size-var=clspv_builtin_library_size
cp "$TMP/mesa_libclc_fma.bc" "$P/empty-libclc/spirv64-unknown-vulkan/libclc.bc"
cp "$TMP/mesa_libclc32_fma.bc" "$P/empty-libclc/spirv32-unknown-vulkan/libclc.bc"
cp "$P/clspv64_builtin_library_fma.h" "$P/clvk-build24b/external/clspv/include/clspv/clspv64_builtin_library.h"
cp "$P/clspv_builtin_library_fma.h" "$P/clvk-build24b/external/clspv/include/clspv/clspv_builtin_library.h"
touch "$P/clvk-build24b/external/clspv/include/clspv/clspv64_builtin_library.h" "$P/clvk-build24b/external/clspv/include/clspv/clspv_builtin_library.h"
cd "$P/clvk-build24b"
ninja clspv 2>&1 | tail -5
