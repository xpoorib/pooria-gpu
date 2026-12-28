# GPUKernel: your own compute shaders, written in WGSL.
#
#   let kernel be GPUKernel.make(gpu, "double", source).
#   GPUKernel.run(kernel, [x, y], "u", [x.length], GPUKernel.groups(x.length, 64)).
#
# The shader's bindings are all in @group(0): the buffers in the order of the
# list, then, if there are parameters, one uniform struct of up to 64 scalars.
# Parameter types are given as letters: f = f32, i = i32, u = u32.
#
# The CPU backend cannot run WGSL. Give a fallback written in POORIA with
# make_with_fallback(), or expect gpu.unsupported there.

use GPU.

type GpuKernel { id as Int, name as Text, fallback as Func }

native gpu_kernel_new(device as Int, name as Text, wgsl as Text, entry as Text) as Int.
native gpu_kernel_free(kernel as Int) as Void.
native gpu_kernel_run(kernel as Int, buffers as List[Int], types as Text, params as List[Num], x as Int, y as Int, z as Int) as Void.
native list_push(xs as List[Any], v as Any) as List[Any].

function no_fallback(buffers as List[GpuBuffer], params as List[Num]) as Void
  raise "this kernel has no fallback".
end

# The entry point must be called main. Errors in the shader raise gpu.kernel
# with the compiler's message.
function make(gpu as GpuDevice, name as Text, wgsl as Text) as GpuKernel
  return GpuKernel { id: gpu_kernel_new(gpu.id, name, wgsl, "main"), name: name, fallback: no_fallback }.
end

# On the CPU backend, run() calls fallback(buffers, params) instead. The
# fallback can use GPU.read(), GPU.write() and every GPU operation.
function make_with_fallback(gpu as GpuDevice, name as Text, wgsl as Text, fallback as Func) as GpuKernel
  let id be 0.
  if not GPU.is_cpu(gpu) then
    set id to gpu_kernel_new(gpu.id, name, wgsl, "main").
  end
  return GpuKernel { id: id, name: name, fallback: fallback }.
end

function free(kernel as GpuKernel) as Void
  gpu_kernel_free(kernel.id).
end

# How many workgroups of a size cover count elements.
function groups(count as Int, size as Int) as Int
  return (count + size - 1) / size.
end

function run_3d(kernel as GpuKernel, buffers as List[GpuBuffer], types as Text, params as List[Num], x as Int, y as Int, z as Int) as Void
  if kernel.id == 0 then
    let fallback be kernel.fallback.
    fallback(buffers, params).
    return.
  end
  let ids as List[Int] be [].
  for b in buffers do
    list_push(ids, b.id).
  end
  gpu_kernel_run(kernel.id, ids, types, params, x, y, z).
end

function run(kernel as GpuKernel, buffers as List[GpuBuffer], types as Text, params as List[Num], x as Int) as Void
  run_3d(kernel, buffers, types, params, x, 1, 1).
end
