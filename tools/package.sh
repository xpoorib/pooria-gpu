#!/usr/bin/env bash
# Packs what `make` built into dist/pooria-gpu-<version>-<platform>.tar.gz,
# then unpacks it elsewhere and runs an example from it.
#
#   tools/package.sh [v0.1.0]     the tag must agree with the sources
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
version=$(python3 -c 'import json; print(json.load(open("pooria.json"))["version"])')
grep -q "define PGPU_VERSION \"$version\"" native/pgpu.h || { echo "pooria.json says $version, native/pgpu.h does not" >&2; exit 1; }
[[ -z ${1:-} || $1 == "v$version" ]] || { echo "tag $1, but the sources are version $version" >&2; exit 1; }

platform=$(python3 -c 'import sys; sys.path.insert(0, "tools"); import fetch_wgpu; print(fetch_wgpu.this_platform())')
name=pooria-gpu-$version-$platform
stage=dist/$name
rm -rf "$stage" "$stage.tar.gz"
mkdir -p "$stage/licenses"
cp bin/por-gpu bin/por-gpu.exe "$stage/" 2>/dev/null || true
cp bin/*wgpu_native.* "$stage/"
cp -R README.md docs examples bench "$stage/"
rm -f "$stage"/examples/*.ppm
cp LICENSE "$stage/licenses/pooria-gpu"
cp third_party/webgpu/LICENSE-wgpu-native-MIT "$stage/licenses/wgpu-native"
cp third_party/webgpu/LICENSE-webgpu-headers "$stage/licenses/webgpu-headers"
for file in ${MINGW_PREFIX:+"$MINGW_PREFIX"/share/licenses/*winpthread*/COPYING}; do
  cp "$file" "$stage/licenses/winpthreads"   # linked into the Windows program
done
tar -czf "$stage.tar.gz" -C dist "$name"
rm -rf "$stage"

# It must work without the compiler, the sources and our environment.
trial=$(mktemp -d)
trap 'rm -rf "$trial"' EXIT
tar -xzf "$stage.tar.gz" -C "$trial"
path=$PATH
if [[ $platform == windows-* ]]; then
  if ldd bin/por-gpu.exe | grep -i "$MINGW_PREFIX"; then
    echo "por-gpu.exe needs the libraries above, which are not part of Windows" >&2
    exit 1
  fi
  path=/usr/bin:$(cygpath "$SYSTEMROOT")/system32
fi
(cd "$trial/$name" && env -u POORIA_GPU_LIBRARY PATH="$path" ./por-gpu run examples/matrix.pooria)
(cd "$trial/$name" && env -u POORIA_GPU_LIBRARY PATH="$path" ./por-gpu run examples/devices.pooria)
echo "packed $stage.tar.gz"
