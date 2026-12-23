#!/usr/bin/env bash
# Builds bin/por-gpu: the POORIA command line with the GPU natives and modules.
#
#   tools/build.sh             # needs git, make, gcc and python3
#   tools/build.sh graphics    # bin/por-gpu-graphics, with POORIA Graphics too
#
# POORIA_LANGUAGE_DIR=<checkout> builds from a local copy instead of cloning.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

LANGUAGE_REF=b52ee819d0db11346a1edef8ec707cb721896152
GRAPHICS_REF=$(cat integrations/graphics.ref 2>/dev/null || true)
what=${1:-core}
name=por-gpu
[[ $what == core ]] || name=por-gpu-$what

checkout() { # repository, revision, directory
  [[ -d $3/.git ]] || git clone --quiet "$1" "$3"
  git -C "$3" cat-file -e "$2^{commit}" 2>/dev/null || git -C "$3" fetch --quiet origin "$2"
  git -C "$3" checkout --quiet --force --detach "$2"
  git -C "$3" clean -fdxq
}

mkdir -p .build bin
work=$PWD/.build/$name
checkout "${POORIA_LANGUAGE_DIR:-https://github.com/xpoorib/pooria-language.git}" "$LANGUAGE_REF" "$work"

case $what in
  core) ;;
  graphics)
    graphics=$PWD/.build/pooria-graphics
    checkout "${POORIA_GRAPHICS_DIR:-https://github.com/xpoorib/pooria-graphics.git}" "$GRAPHICS_REF" "$graphics"
    cp "$graphics"/native/*.[ch] "$work/src/"
    cp "$graphics"/src/*.por "$work/lib/"
    python3 "$graphics/tools/patch_language.py" "$work"
    cp integrations/GPUGraphics.por "$work/lib/"
    ;;
  *) echo "unknown target $what" >&2; exit 2 ;;
esac

python3 tools/embed_kernels.py kernels native/pgpu_kernels.h
cp native/*.[ch] third_party/webgpu/*.h "$work/src/"
cp src/*.por "$work/lib/"
python3 tools/patch_language.py "$work"

exe=
flags=(CFLAGS="-std=c11 -Wall -Wextra -O2 -g -Isrc ${EXTRA_CFLAGS:-}")
case $(uname -s) in
  MINGW* | MSYS* | CYGWIN*) exe=.exe ;; # the language's Makefile has the libraries
  Linux) flags+=(LDFLAGS="-lm -ldl ${EXTRA_CFLAGS:-}") ;;
  *) flags+=(LDFLAGS="-lm ${EXTRA_CFLAGS:-}") ;;
esac
make -C "$work" -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)" por "${flags[@]}" >"$work/build.log" 2>&1 ||
  { cat "$work/build.log" >&2; exit 1; }
if grep -A3 'src/pgpu_.*warning' "$work/build.log" >&2; then echo "warnings in the GPU sources" >&2; exit 1; fi
cp "$work/por$exe" "bin/$name$exe.new"
mv -f "bin/$name$exe.new" "bin/$name$exe"
echo "built bin/$name$exe"
