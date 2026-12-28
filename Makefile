# make            bin/por-gpu and the WebGPU library
# make test       C tests, sanitizers and POORIA tests on every device found
# make examples   run the examples
# make integrations   build and test with POORIA AI, Graphics, Game and Vision
# make bench      CPU against GPU
.PHONY: all build test test-c test-asan test-por examples integrations bench clean
CC ?= gcc
CORE = native/pgpu_core.c native/pgpu_ops.c native/pgpu_cpu.c native/pgpu_webgpu.c
FLAGS = -std=c11 -Wall -Wextra -Werror -g -Inative -Ithird_party/webgpu
LIBS = -lm $(if $(filter Linux,$(shell uname -s)),-ldl)
export POORIA_GPU_LIBRARY ?= $(wildcard $(CURDIR)/bin/*wgpu_native*)

all: build
	python3 tools/fetch_wgpu.py

build:
	tools/build.sh

native/pgpu_kernels.h: $(wildcard kernels/*.wgsl) tools/embed_kernels.py
	python3 tools/embed_kernels.py kernels $@

test: test-c test-asan test-por

.build/test_core: tests/c/test_core.c $(CORE) native/pgpu.h native/pgpu_internal.h native/pgpu_kernels.h
	@mkdir -p .build
	$(CC) $(FLAGS) -O2 -o $@ tests/c/test_core.c $(CORE) $(LIBS)

.build/test_core_asan: tests/c/test_core.c $(CORE) native/pgpu.h native/pgpu_internal.h native/pgpu_kernels.h
	@mkdir -p .build
	$(CC) $(FLAGS) -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -o $@ tests/c/test_core.c $(CORE) $(LIBS)

test-c: .build/test_core
	.build/test_core $(DEVICE)

test-asan: .build/test_core_asan
	.build/test_core_asan $(DEVICE)

test-por:
	bin/por-gpu test tests/core

examples:
	bin/por-gpu run examples/devices.pooria
	bin/por-gpu run examples/matrix.pooria
	bin/por-gpu run examples/image.pooria
	bin/por-gpu run examples/parallel.pooria
	bin/por-gpu run examples/kernel.pooria

# Vision runs OpenCV in Python: POORIA_VISION_PYTHON names one that has numpy,
# opencv-contrib-python-headless and onnxruntime.
integrations: export POORIA_VISION_PYTHON ?= python3
integrations: export POORIA_VISION_BACKEND = $(CURDIR)/.build/pooria-vision/backend
integrations:
	tools/build.sh full
	bin/por-gpu-full run tests/full/full_test.pooria
	tools/build.sh game -DPG_NULL_WINDOW=ON
	bin/pooria-game-gpu run tests/game/game_test.pooria
	tools/build.sh vision
	bin/pooria-vision-gpu run tests/vision/vision_test.pooria

bench:
	bin/por-gpu run bench/bench.pooria

clean:
	rm -rf .build bin dist
