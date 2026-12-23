# Choosing a backend

POORIA GPU needed one way to compute that reaches Intel, AMD, NVIDIA and Apple GPUs on Linux, Windows and macOS, without asking users to install more than a graphics driver. That is WebGPU, through [wgpu-native](https://github.com/gfx-rs/wgpu-native).

| | Reaches | Users must install | Kernels in | Verdict |
| --- | --- | --- | --- | --- |
| **WebGPU** (wgpu-native) | Every vendor, on Vulkan, Metal and Direct3D 12 | nothing: one 9 MB library ships with the program | WGSL, compiled at run time | **implemented** |
| Vulkan compute | Every vendor on Linux and Windows; macOS only through a translation layer | nothing | SPIR-V, which needs a compiler in the build | most control, most code; WebGPU already runs on it |
| OpenCL | Many GPUs, and CPUs | a vendor's OpenCL runtime, often a separate package on Linux | OpenCL C, compiled at run time | has 64-bit numbers; [deprecated on macOS](https://developer.apple.com/opencl/) |
| CUDA | NVIDIA only | the NVIDIA driver | CUDA C++, needs NVIDIA's compiler | fastest where it runs, with tuned libraries; could never be the basis |
| Metal, Direct3D 12 directly | one system each | nothing | MSL, HLSL | WebGPU already runs on them |
| ROCm, oneAPI/SYCL | mostly one vendor each | large toolkits | C++ | for clusters, not for users' laptops |

## What WebGPU costs

- **No 64-bit numbers.** The standard has f32, i32 and u32. wgpu-native can offer f64 on some Vulkan drivers, but not on Metal, so using it would make programs work on some machines only.
- **Less speed at the very top.** There are no tuned matrix libraries behind it, as there are with CUDA.
- **An interface that still moves.** Function layouts change between major versions of wgpu-native, so the program accepts version 29 only and says so otherwise.

## How the backend is loaded

The library is opened at run time and not linked. If it is missing, has the wrong version or finds no driver, the program works on the CPU and `GPU.problem()` says why.

wgpu supports [Vulkan, Metal and Direct3D 12 fully](https://github.com/gfx-rs/wgpu) and OpenGL as best effort. OpenGL is therefore not tried unless `POORIA_GPU_API=gl` asks for it, and it is untested here.

## Adding another

A backend fills in the table `pgpu_backend` in `native/pgpu_internal.h`; the CPU backend in `pgpu_cpu.c` is the smaller example. The tests compare any device with the CPU reference, so a new backend needs no new tests. CUDA would be the first worth adding, for matrix products on NVIDIA cards, once there are measurements on such a card that show WebGPU falling short.
