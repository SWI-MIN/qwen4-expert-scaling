#!/usr/bin/env bash
# Build the research libraries, not a replacement CUDA backend.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
: "${Q4_WORK:?Set Q4_WORK to an absolute private work directory}"
[[ "$Q4_WORK" == /* ]]
root="$Q4_WORK/engine"
src="$root/src"
out="$root/build"
commit=d5805a310531ead22814f7be4c148252bb0bcb4b
mkdir -p "$root"
if [[ -e "$src" || -e "$out" ]]; then
    echo "Use a fresh Q4_WORK to avoid changing an existing checkout." >&2
    exit 1
fi
git clone --no-hardlinks --depth 1 --branch b13683 "${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}" "$src"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
cmp "$src/LICENSE" "$here/LICENSE.llama.cpp"
apply_patch_file() {
    git -C "$src" apply --check "$here/$1.patch"
    git -C "$src" apply "$here/$1.patch"
}
verify_file() { printf '%s  %s\n' "$1" "$src/$2" | sha256sum -c -; }
build_lib() {
    cmake --build "$out" --target "$1" -j "${JOBS:-4}"
    mkdir -p "$root/$2/lib"
    cp -L "$out/bin/lib$1.so.1" "$root/$2/lib/lib$1.so.1"
}
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_NUMBER=13683 -DLLAMA_BUILD_COMMIT=d5805a310
apply_patch_file alpha
verify_file d47471f8820832ffe87c5e64cfcdee404f40852620ef208c2375af5f7d28f871 src/llama-graph.cpp
build_lib llama fixed
git -C "$src" apply -R "$here/alpha.patch"
apply_patch_file routing
cp "$here/router.hpp" "$src/src/"
verify_file 02b0a80f25625a478a4e87379d2d9d8ec17a5b9f6c88f407abf9301c654fde72 src/llama-graph.cpp
verify_file 9e115b7536bd3828169d176a718459af6cf8a97d41a7132d8f9d6ae9d4456e24 src/router.hpp
build_lib llama dynamic
python3 - "$here" "$src/src/router.hpp" <<'PY'
import sys
from pathlib import Path
h=Path(sys.argv[2])
s=h.read_text()
anchor='const double threshold=t[26];'
assert s.count(anchor)==1
s=s.replace('static int select_k',(Path(sys.argv[1])/'gaps.hpp').read_text()+'\nstatic int select_k')
h.write_text(s.replace(anchor,anchor+'\n    if(mode>=6)return gap_k(w,l,u,mode);'))
PY
verify_file 79993feaecdcb3222f67f822de8dbddb6941d9c9462483dfc7d3d233f5717cd1 src/router.hpp
build_lib llama gaps
apply_patch_file budget
verify_file 015e505aa95bbde447966322fdadcf5cd502c5fb4f7bca5e4ebf83350e810407 common/sampling.cpp
build_lib llama-common budget
c++ -O2 -std=c++17 -I"$src/ggml/include" "$here/check_routes.cpp" \
  -L"$out/bin" -lggml-base -Wl,-rpath,"$out/bin" -o "$root/check_routes"
"$root/check_routes" >"$root/checks.tsv"
python3 -B "$here/test_gaps.py"
(cd "$root" && sha256sum {fixed,dynamic,gaps,budget}/lib/*.so.1 > libraries.sha256)
echo 'Built and tested four libraries. Supply the matching b13683 CUDA distribution separately.'
