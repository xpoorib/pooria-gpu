# Matrix multiplication three ways: in POORIA, on the CPU backend and on the
# best device. The results must agree.
use GPU.
use GPUMatrix.
use Collections.
use Time.

fix SIZE be 64.

function in_pooria(a as List[Num], b as List[Num], n as Int) as List[Num]
  let out as List[Num] be [].
  for r from 0 to n - 1 do
    for c from 0 to n - 1 do
      let total as Num be 0.0.
      for k from 0 to n - 1 do
        set total to total + a[r * n + k] * b[k * n + c].
      end
      Collections.push(out, total).
    end
  end
  return out.
end

function on_device(gpu as GpuDevice, n as Int) as List[Num]
  let a be GPUMatrix.random(gpu, n, n, 1, -1.0, 1.0).
  let b be GPUMatrix.random(gpu, n, n, 2, -1.0, 1.0).
  let warm be GPUMatrix.multiply(a, b).   # the first use compiles the kernel
  GPU.finish(gpu).
  let start be Time.clock().
  let result be GPUMatrix.to_list(GPUMatrix.multiply(a, b)).
  print(gpu.name + ", " + to_text(n) + " x " + to_text(n) + ": " + to_text(Time.elapsed(start) * 1000.0) + " ms").
  return result.
end

let cpu be GPU.open_as("cpu").
let gpu be GPU.open().

let a be GPUMatrix.to_list(GPUMatrix.random(cpu, SIZE, SIZE, 1, -1.0, 1.0)).
let b be GPUMatrix.to_list(GPUMatrix.random(cpu, SIZE, SIZE, 2, -1.0, 1.0)).
let start be Time.clock().
let reference be in_pooria(a, b, SIZE).
print("POORIA loops, " + to_text(SIZE) + " x " + to_text(SIZE) + ": " + to_text(Time.elapsed(start) * 1000.0) + " ms").

let small be GPU.difference(on_device(gpu, SIZE), reference).
print("largest difference from POORIA: " + to_text(small)).
assert(small < 0.00005, "the device disagrees with POORIA").

let large be GPU.difference(on_device(gpu, 512), on_device(cpu, 512)).
print("largest difference from the CPU backend: " + to_text(large)).
assert(large < 0.0005, "the device disagrees with the CPU backend").

GPU.close(gpu).
GPU.close(cpu).
