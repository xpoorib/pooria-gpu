#!/usr/bin/env bash
# Builds a POORIA command line with the GPU natives and modules in it.
#
#   tools/build.sh           bin/por-gpu            the language and POORIA GPU
#   tools/build.sh full      bin/por-gpu-full       + POORIA Graphics and AI
#   tools/build.sh game      bin/pooria-game-gpu    + POORIA Game
#   tools/build.sh vision    bin/pooria-vision-gpu  + POORIA Vision
#
# Needs git, make, gcc and python3; game and vision also cmake 3.19 (extra
# arguments go to it). The other repositories are cloned into .build/ at the
# revisions in integrations/versions.sh; POORIA_SOURCES=<directory with local
# clones> saves the download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
source integrations/versions.sh
target=${1:-core}
shift || true

checkout() { # name, revision, directory
  local from=${POORIA_SOURCES:+$POORIA_SOURCES/$1}
  [[ -d $3/.git ]] || git clone --quiet "${from:-https://github.com/xpoorib/$1.git}" "$3"
  git -C "$3" cat-file -e "$2^{commit}" 2>/dev/null || git -C "$3" fetch --quiet origin "$2"
  git -C "$3" checkout --quiet --force --detach "$2"
  git -C "$3" clean -fdxq
}
install_as() { # built file, name
  cp "$1" "bin/$2.new"
  mv -f "bin/$2.new" "bin/$2"
  echo "built bin/$2"
}

exe=
case $(uname -s) in MINGW* | MSYS* | CYGWIN*) exe=.exe ;; esac
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
mkdir -p .build bin
python3 tools/embed_kernels.py kernels native/pgpu_kernels.h

with_make() { # name
  local work=$root/.build/$1
  checkout pooria-language "$LANGUAGE_REF" "$work"
  if [[ $1 == por-gpu-full ]]; then
    local graphics=$root/.build/pooria-graphics ai=$root/.build/pooria-ai
    checkout pooria-graphics "$GRAPHICS_REF" "$graphics"
    checkout pooria-ai "$AI_REF" "$ai"
    cp "$graphics"/native/*.[ch] "$work/src/"
    cp "$graphics"/src/*.pooria "$ai/src/AI.pooria" integrations/graphics/GPUGraphics.pooria "$work/lib/"
    python3 "$graphics/tools/patch_language.py" "$work"
  fi
  cp native/*.[ch] third_party/webgpu/*.h "$work/src/"
  cp src/*.pooria "$work/lib/"
  python3 tools/patch_language.py "$work"
  local flags=(CFLAGS="-std=c11 -Wall -Wextra -O2 -g -Isrc ${EXTRA_CFLAGS:-}")
  case $(uname -s) in
    Linux) flags+=(LDFLAGS="-lm -ldl ${EXTRA_CFLAGS:-}") ;;
    Darwin) flags+=(LDFLAGS="-lm ${EXTRA_CFLAGS:-}") ;;
    *) export LDFLAGS=-static ;; # its Makefile adds the libraries; no MinGW DLLs to ship
  esac
  make -C "$work" -j"$jobs" por "${flags[@]}" >"$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
  if grep -A3 'src/pgpu_.*warning' "$work/build.log" >&2; then
    echo "warnings in the GPU sources" >&2
    exit 1
  fi
  install_as "$work/por$exe" "$1$exe"
}

with_cmake() { # name, revision, cmake arguments
  local name=$1 work=$root/.build/$1
  checkout "$name" "$2" "$work"
  shift 2
  cp src/*.pooria "$work/modules/"
  if [[ $name == pooria-vision ]]; then
    checkout pooria-language "$LANGUAGE_REF" "$work/third_party/pooria-language"
    cp integrations/vision/GPUVision.pooria "$work/modules/"
  fi
  cmake -S "$work" -B "$work/build" -DPGPU_ROOT="$root" \
    -DCMAKE_PROJECT_"${name/-/_}"_INCLUDE="$root/integrations/cmake/pooria_gpu.cmake" "$@" >/dev/null
  cmake --build "$work/build" --parallel "$jobs" >"$work/build.log" 2>&1 || { tail -40 "$work/build.log" >&2; exit 1; }
  install_as "$work/build/$name$exe" "$name-gpu$exe"
}

case $target in
  core) with_make por-gpu ;;
  full) with_make por-gpu-full ;;
  game) with_cmake pooria-game "$GAME_REF" "$@" ;;
  vision) with_cmake pooria-vision "$VISION_REF" "$@" ;;
  *) echo "unknown target $target; see the top of tools/build.sh" >&2; exit 2 ;;
esac
