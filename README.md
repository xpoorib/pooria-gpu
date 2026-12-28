# POORIA GPU

GPU computing for [POORIA](https://github.com/xpoorib/pooria-language): arithmetic on large buffers, matrices, image filters and your own compute shaders. It uses whatever graphics card the machine has through Vulkan, Metal or Direct3D 12, integrated Intel graphics included, and runs the same program on the CPU when there is none. NVIDIA hardware is not required.

```
use GPU.
use GPUMatrix.

let gpu be GPU.open().                                  # the best GPU, or the CPU
print("computing on " + gpu.name).

let a be GPUMatrix.random(gpu, 1024, 1024, 1, -1.0, 1.0).
let b be GPUMatrix.random(gpu, 1024, 1024, 2, -1.0, 1.0).
let c be GPUMatrix.multiply(a, b).                      # returns at once
print(GPU.greatest(c.data)).                            # waits for the result

GPU.close(gpu).                                         # frees everything
```

> **What has been tested.** Every operation is compared with a CPU reference on Mesa lavapipe (Vulkan) and Microsoft WARP (Direct3D 12), which are software drivers, and on the virtual Metal GPU of a macOS machine at GitHub. It has not been run directly on a graphics card yet, Intel, AMD or NVIDIA. [docs/HARDWARE.md](docs/HARDWARE.md) has the details and says how to report results from yours.

## Getting it

GPU code needs native functions, which a POORIA package cannot carry, so POORIA GPU is its own build of the POORIA command line, `por-gpu`. It runs ordinary POORIA programs too.

Release archives are on the [releases page](https://github.com/xpoorib/pooria-gpu/releases). To build it yourself you need git, make, gcc and Python 3 (on Windows, MSYS2 with its UCRT64 toolchain):

```sh
make                 # bin/por-gpu, and the WebGPU library next to it
make examples
make test            # compares every device found with the CPU reference
make bench
```

`bin/por-gpu run examples/devices.pooria` lists the devices it finds. If your GPU is missing, install the vendor's current driver; on Linux that is usually the `mesa-vulkan-drivers` package.

## Modules

| Module | For |
| --- | --- |
| `GPU` | devices, buffers, transfers, element-wise arithmetic, reductions, asynchronous reads, fences |
| `GPUMatrix` | products, transposes, row operations |
| `GPUImage` | blur, edges, sharpen, resize, colour adjustments, any convolution |
| `GPUKernel` | compute shaders written in WGSL, with an optional POORIA fallback |
| `GPUProfiler` | time per operation, from the GPU's own clock where the driver has one |
| `GPUAI` | vector search that returns what `AI.retrieve()` of POORIA AI returns |
| `GPUData` | statistics and correlations of number columns |
| `GPUGame` | particle systems that move like those of POORIA Game |
| `GPUGraphics` | images of POORIA Graphics to the GPU and back |
| `GPUVision` | images of POORIA Vision to the GPU and back |

[docs/API.md](docs/API.md) describes them all. The last two need the other project's functions, so they come with larger builds: `tools/build.sh full` (Graphics and AI), `game` and `vision`. `make integrations` builds and tests all three.

## Worth knowing

- **Numbers are 32-bit on the GPU.** POORIA's `Num` has about 16 digits, a buffer element about 7.
- **Small jobs are faster on the CPU.** Sending work to a GPU has a fixed cost. On the one GPU measured so far, a wide blur of a full HD image ran 22 times as fast as on one CPU core and a 128 x 128 matrix product much slower. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the numbers; `make bench` gives you yours.
- **Device memory is not garbage collected.** Free buffers, wrap work in `GPU.scope()`, or close the device.
- **`GPU.open()` never picks a software driver.** It takes a real GPU or the built-in CPU backend, which is faster than an imitation of a GPU.

## More

- [docs/API.md](docs/API.md): every module, errors and settings
- [docs/HARDWARE.md](docs/HARDWARE.md): what was tested and what is experimental
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): GPU against CPU, measured
- [docs/BACKENDS.md](docs/BACKENDS.md): why WebGPU, compared with OpenCL, Vulkan, CUDA and others
- [docs/POORIA_KERNELS.md](docs/POORIA_KERNELS.md): what it would take to compile POORIA itself to GPU kernels; not available today
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): how the code is laid out, tests and releases

MIT licence. The WebGPU library is [wgpu-native](https://github.com/gfx-rs/wgpu-native), under MIT or Apache-2.0.
