# The POORIA API

All modules are built into `por-gpu`; `use GPU.` is enough. The comments in `src/*.pooria` say more about single functions, and `examples/` has complete programs.

- [Devices](#devices)
- [Buffers](#buffers)
- [Arithmetic](#arithmetic)
- [Waiting, and not waiting](#waiting-and-not-waiting)
- [GPUMatrix](#gpumatrix), [GPUImage](#gpuimage), [GPUKernel](#gpukernel), [GPUProfiler](#gpuprofiler)
- [With other POORIA projects](#with-other-pooria-projects)
- [Errors](#errors)
- [Settings](#settings)

## Devices

| Function | |
| --- | --- |
| `GPU.devices()` | a map for each device: `name`, `vendor`, `driver`, `api`, `kind`, `evidence`, limits |
| `GPU.open()` | the best GPU, or the CPU backend when there is none |
| `GPU.open_as(choice)` | `"gpu"`, `"discrete"`, `"integrated"`, `"software"` or `"cpu"`; an error if there is none |
| `GPU.open_index(i)` | the device at that place in `GPU.devices()` |
| `GPU.close(gpu)` | frees the device and all its buffers |
| `GPU.with_device(work)` | opens a device, calls `work(gpu)`, closes the device even after an error |
| `GPU.with_fallback(work)` | the same, and calls `work` again on the CPU if the GPU fails or runs out of memory |
| `GPU.info(gpu)`, `GPU.stats(gpu)` | facts and limits; buffers, bytes and work so far |
| `GPU.problem()` | why there is no GPU, in words; empty when there is one |

## Buffers

A buffer holds 32-bit elements on the device: `f32`, `i32` or `u32`. A `Num` is rounded to about 7 digits on the way in.

| Function | |
| --- | --- |
| `GPU.nums(gpu, list)`, `GPU.ints`, `GPU.words` | a buffer of f32, i32, u32 from a list |
| `GPU.empty(gpu, dtype, n)`, `GPU.fill(gpu, n, value)`, `GPU.range(gpu, n, start, step)` | without a list |
| `GPU.random(gpu, n, seed)` | in [0, 1), the same numbers on every device |
| `GPU.read(b)`, `GPU.read_ints(b)`, `GPU.read_part(b, first, count)` | back to a list; waits |
| `GPU.write(b, first, list)`, `GPU.copy(b)`, `GPU.copy_part(...)` | change or copy a buffer |
| `GPU.free(b)` | gives the memory back |
| `GPU.scope(work)`, `GPU.keep(b)` | frees every buffer `work` made, except the kept ones |

POORIA's garbage collector does not see device memory. In a loop, use a scope:

```
for step from 1 to 1000 do
  GPU.scope(function() as Void
    let moved be GPU.axpy(0.01, velocity, position).
    GPU.copy_part(position, 0, moved, 0, moved.length).
  end).                                   # moved is freed here
end
```

## Arithmetic

Each of these returns a new buffer and does not wait.

- Two buffers: `add`, `sub`, `mul`, `div`, `pow`, `lesser`, `greater`, and `axpy(a, x, y)` for `a * x + y`.
- One buffer: `scale`, `shift`, `clamp`, `neg`, `abs`, `square`, `root`, `exp`, `log`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `floor`.

Reductions wait and return a number: `sum`, `product`, `least`, `greatest`, `dot`, `mean`, `norm`, `index_of_least`, `index_of_greatest`. `GPU.reduce(op, x)` leaves the result on the device, as a buffer of one element.

## Waiting, and not waiting

Operations are recorded and sent to the GPU in batches. Only reading waits, so a program can do something else in between:

```
let result be GPU.read_later(GPU.sin(x)).    # starts, returns at once
while not GPU.ready(result) do
  draw_the_next_frame().
end
print(GPU.take(result)).
```

`GPU.flush(gpu)` sends the recorded work now, and `GPU.finish(gpu)` waits for all of it. `GPU.fence(gpu)` marks a point in the work; `GPU.passed(fence)` asks and `GPU.wait(fence)` waits.

The CPU backend works at once, so there everything is ready immediately.

## GPUMatrix

`of(buffer, rows, cols)`, `from_list`, `from_rows`, `zeros`, `identity`, `random`, `to_list`, `to_rows`, `free`; `multiply`, `apply` (matrix times vector), `transpose`, `add`, `sub`, `scale`, `add_row`, `row_norms`. Rows are stored one after the other, and `m.data` is the buffer.

## GPUImage

Pixels are `0xRRGGBBAA`, as in POORIA Graphics. `from_pixels`, `to_pixels`, `load_ppm`, `save_ppm`, `free`; `grayscale`, `invert`, `threshold`, `adjust(img, brightness, contrast)`, `box_blur`, `gaussian_blur`, `sharpen`, `edges`, `resize`, `resize_nearest`, and `convolve` with your own weights. Images can be up to 16384 pixels wide and high.

## GPUKernel

Your own compute shaders, in WGSL. Buffers are bound in the order of the list at `@group(0)`; parameters come after them as one uniform struct.

```
let kernel be GPUKernel.make_with_fallback(gpu, "double", source, in_pooria).
GPUKernel.run(kernel, [x, y], "fu", [2.0, x.length], GPUKernel.groups(x.length, 64)).
```

`"fu"` says that the parameters are an f32 and a u32. The last number is how many workgroups to run. A mistake in the shader raises `gpu.kernel` with the compiler's message and line. The CPU backend cannot run WGSL, so it calls `in_pooria(buffers, params)`; without a fallback, `GPUKernel.make` raises `gpu.unsupported` there. `examples/kernel.pooria` shows both versions of the Game of Life.

## GPUProfiler

```
GPUProfiler.start(gpu).
...
print(GPUProfiler.report(gpu)).       # calls, total and slowest time per operation
```

Times come from the GPU where the driver supports it; the first line says `gpu time` or `host time`. Host times include the cost of submitting.

## With other POORIA projects

| Project | Module | What it adds | Compared with |
| --- | --- | --- | --- |
| [AI](https://github.com/xpoorib/pooria-ai) | `GPUAI` | `index`, `scores`, `retrieve`: vector search for retrieval | `AI.cosine_similarity`, `AI.retrieve`: same hits, scores within 1e-6 |
| [Data](https://github.com/xpoorib/pooria-data) | `GPUData` | `describe`, `standardize`, `correlations` | loops in POORIA; the project has no code of its own yet, so columns are plain lists |
| [Graphics](https://github.com/xpoorib/pooria-graphics) | `GPUGraphics` | `upload`, `download`, `blur` | `Image`: identical pixels for grayscale, invert, threshold and blur of opaque images |
| [Vision](https://github.com/xpoorib/pooria-vision) | `GPUVision` | `upload`, `download` | OpenCV: identical box blur away from the edges. Goes through a temporary file, so not for video |
| [Game](https://github.com/xpoorib/pooria-game) | `GPUGame` | `burst`, `update`, `positions`, `alive`: particles by the ten thousand | `Particles.update`: within 0.0004 pixels after 60 steps |

`tools/build.sh full`, `game` and `vision` build the command lines that contain both sides. The other projects are used as they are, at the revisions in `integrations/versions.sh`. This has been tested on Linux only.

## Errors

GPU errors are ordinary POORIA errors with these kinds:

| Kind | |
| --- | --- |
| `gpu.device` | there is no such device, or its driver failed |
| `gpu.memory` | too large for the device, or it is full |
| `gpu.kernel` | a mistake in WGSL or in the bindings |
| `gpu.lost` | the device went away: driver restart, unplugged, a kernel that ran too long |
| `gpu.unsupported` | the CPU backend was asked to run WGSL |
| `gpu.value` | a wrong argument |
| `handle` | a buffer or device that was already freed |

```
attempt
  let big be GPU.empty(gpu, "f32", 4000000000).
rescue e as Error
  print(e.kind + ": " + e.message).
end
```

## Settings

| Variable | |
| --- | --- |
| `POORIA_GPU_DEVICE` | what `GPU.open()` takes: any choice of `open_as` |
| `POORIA_GPU_API` | `vulkan`, `metal`, `d3d12` or `gl` only |
| `POORIA_GPU_LIBRARY` | path of the WebGPU library, if it is not next to the program |
| `POORIA_GPU_DISABLE=1` | CPU only |
