#!/usr/bin/env bash
# Rebuild the persistent RX580 clvk/clspv runtime from upstream archives.
# Tested 2026-12-27 on Ubuntu with LLVM 24 (/usr/lib/llvm-24), Vulkan RADV, ninja.
set -euo pipefail
RX=/home/hadoop/RX580
P=$RX/persist
A=$P/archives
mkdir -p "$A" "$P/clvk-src" "$P/clspv-src" "$P/clvk-build24b" "$P/icd" \
         "$RX/cache/sycl-cache-clvk" "$RX/cache/clvk-pipeline-cache"
cd "$A"
fetch() { # fetch <output> <url>
  [ -s "$1" ] || curl -fsSL --retry 3 --max-time 300 "$2" -o "$1"
}
fetch clvk.tar.gz 'https://gh-proxy.com/https://github.com/kpet/clvk/archive/4e82a06274786c957b15153e88a57f03f9dd9aaa.tar.gz'
fetch OpenCL-Headers.tar.gz 'https://gh-proxy.com/https://github.com/KhronosGroup/OpenCL-Headers/archive/82f60316cc142e7b21dc1d8983b26de18858fbd9.tar.gz'
fetch SPIRV-Headers.tar.gz 'https://gh-proxy.com/https://github.com/KhronosGroup/SPIRV-Headers/archive/f6f78c717057ac7f5f3ea021f3f962aaf9d4da7e.tar.gz'
fetch SPIRV-LLVM-Translator.tar.gz 'https://gh-proxy.com/https://github.com/KhronosGroup/SPIRV-LLVM-Translator/archive/669f00e5a3f569aa8316e26998d0789ed0f164e1.tar.gz'
fetch SPIRV-Tools.tar.gz 'https://ghproxy.net/https://github.com/KhronosGroup/SPIRV-Tools/archive/b1d2dc272aee6e6c9454d202fe88cbcbbeaab72c.tar.gz'
fetch clspv.tar.gz 'https://gh-proxy.com/https://github.com/google/clspv/archive/a2f3e19d4ad1e876894251632e20c557518ddfd2.tar.gz'

rm -rf "$P/clvk-src"/* "$P/clspv-src"/*
tar -xzf clvk.tar.gz -C "$P/clvk-src" --strip-components=1
for name in OpenCL-Headers SPIRV-Headers SPIRV-LLVM-Translator SPIRV-Tools; do
  rm -rf "$P/clvk-src/external/$name"; mkdir -p "$P/clvk-src/external/$name"
  tar -xzf "$name.tar.gz" -C "$P/clvk-src/external/$name" --strip-components=1
done
tar -xzf clspv.tar.gz -C "$P/clspv-src" --strip-components=1

patch -p1 -d "$P/clvk-src" < "$RX/clvk-recovery/clvk_all_fast_v5.patch"
patch -p3 -d "$P/clspv-src" < "$RX/clvk-recovery/clspv_all_fast_v2.patch"
python3 - <<'PY'
p='/home/hadoop/RX580/persist/clvk-src/src/device.hpp'
s=open(p).read()
old='return 0 && m_features.features.shaderFloat64;'
new='return m_features.features.shaderFloat64;'
assert old in s, 'supports_fp64 patch anchor not found'
open(p,'w').write(s.replace(old, new, 1))
PY

python3 - <<'PY'
import os
RX='/home/hadoop/RX580/persist'
layout=RX+'/llvm24-layout'
for link,target in {
 f'{layout}/include':'/usr/lib/llvm-24/include',
 f'{layout}/tools/clang/include':'/usr/lib/llvm-24/include',
 f'{layout}/lib/cmake/llvm':'/usr/lib/llvm-24/lib/cmake/llvm',
}.items():
 os.makedirs(os.path.dirname(link),exist_ok=True)
 if not os.path.lexists(link): os.symlink(target,link)
os.makedirs(f'{layout}/lib/cmake/clang',exist_ok=True)
with open(f'{layout}/lib/cmake/clang/ClangConfig.cmake','w') as f:
 f.write('''# Minimal ClangConfig for distro-installed LLVM 24
set(CLANG_LIBRARY_DIR "/usr/lib/llvm-24/lib")
foreach(_clang_lib clangAST clangBasic clangCodeGen clangFrontend clangSerialization)
  if (NOT TARGET ${_clang_lib})
    add_library(${_clang_lib} SHARED IMPORTED GLOBAL)
    set_target_properties(${_clang_lib} PROPERTIES IMPORTED_LOCATION "${CLANG_LIBRARY_DIR}/libclang-cpp.so.24.0")
  endif()
endforeach()
''')
src=RX+'/llvm24-clang-layout'
for link,target in {
 f'{src}/include':'/usr/lib/llvm-24/include',
 f'{src}/lib/Headers':'/usr/lib/llvm-24/lib/clang/24/include',
}.items():
 os.makedirs(os.path.dirname(link),exist_ok=True)
 if not os.path.lexists(link): os.symlink(target,link)
PY
mkdir -p "$P/clvk-build24b/external/clspv/third_party"
ln -sfn "$P/llvm24-layout" "$P/clvk-build24b/external/clspv/third_party/llvm"
cmake -S "$P/clvk-src" -B "$P/clvk-build24b" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCLVK_BUILD_TESTS=OFF -DCLSPV_BUILD_TESTS=OFF \
  -DCLVK_COMPILER_AVAILABLE=ON -DCLVK_ENABLE_SPIRV_IL=ON -DCLVK_CLSPV_ONLINE_COMPILER=OFF \
  -DEXTERNAL_LLVM=1 -DBASE_LLVM_VERSION=24.0.0 \
  -DCLSPV_SOURCE_DIR="$P/clspv-src" \
  -DCLSPV_LLVM_SOURCE_DIR=/usr/lib/llvm-24 \
  -DCLSPV_CLANG_SOURCE_DIR="$P/llvm24-clang-layout" \
  -DCLSPV_LLVM_BINARY_DIR="$P/llvm24-layout" \
  -DCLSPV_EXTERNAL_LIBCLC_DIR="$P/empty-libclc" \
  -DLLVM_SPIRV_INCLUDE_TESTS=OFF -DCLVK_BUILD_SPIRV_TOOLS=ON
ninja -C "$P/clvk-build24b" -j4 llvm-spirv clspv
"$RX/scripts/setup_custom_libclc.sh"
ninja -C "$P/clvk-build24b" -j4 OpenCL
printf '%s\n' "$P/clvk-build24b/libOpenCL.so.0.1" > "$P/icd/clvk.icd"
echo "Rebuilt $P/clvk-build24b/libOpenCL.so.0.1"
