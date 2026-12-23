# Tested hardware

`GPU.devices()` labels every device with its evidence:

| Label | Meaning |
| --- | --- |
| `reference` | the CPU backend that the others are compared with |
| `software-tested` | the test suite passes on a software driver of this API; a real card of this API uses the same code here, but its own driver |
| `experimental` | not covered by tests |

A `hardware-tested` label will follow when the suite has passed on a physical GPU. **None has been tested yet.**

A physical GPU is always labelled `experimental`, whatever its API.

## Results

| Device | API | Kind | Where | Result |
| --- | --- | --- | --- | --- |
| POORIA CPU reference | none | CPU | everywhere | 101 checks of its own |
| Mesa lavapipe (llvmpipe, Mesa 25.2.8) | Vulkan | software | GitHub Actions, Ubuntu 24.04 | 904 checks pass |
| Microsoft WARP (Basic Render Driver) | Direct3D 12 | software | GitHub Actions, Windows Server 2022 | 904 checks pass |
| Google SwiftShader | Vulkan | software | by hand, Debian 12 | 904 checks pass |
@METAL@
| Intel, AMD, NVIDIA and other cards | Vulkan, Direct3D 12 | hardware | | not tested |
| any | OpenGL | | | not tested, and only used with `POORIA_GPU_API=gl` |

The checks run every operation on the CPU reference and on the device with the same input and compare the results. On SwiftShader these are the largest differences:

| Operations | Largest difference |
| --- | --- |
| add, sub, mul, div, matrix product, transpose, all image filters, random numbers | none |
| exp, log, pow, tanh, sigmoid, row lengths | 1.5e-6 |
| sin, cos, from -3.14 to 3.14 | 1.9e-4 |

Drivers may be less accurate than this. The tests allow what the WGSL rules allow, for example 1e-3 for sin and cos.

Long sums and products drift further from a double-precision result, because every step rounds to 32 bits: a product of 100,000 factors near 1 came out as 0.988533 instead of 0.988570.

## Which GPUs should work

Any with a driver for Vulkan, Metal or Direct3D 12 that [wgpu](https://github.com/gfx-rs/wgpu) accepts. For Intel's integrated graphics on Linux, Mesa's current driver covers Skylake (Gen9) and later, and a [separate legacy driver](https://www.phoronix.com/news/Intel-ANV-HASVK-Split-Merged) covers Ivy Bridge to Broadwell. On Windows, Direct3D 12 comes first, and Vulkan is used for cards that only have that.

## Report a result

On a machine with a GPU:

```sh
make
make test-c DEVICE=gpu 2>&1 | tee result.txt
make bench | tee -a result.txt
```

Open an issue with `result.txt`. It names the card, the driver and the largest difference for each operation.
