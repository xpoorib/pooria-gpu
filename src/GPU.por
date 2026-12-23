# GPU: compute devices, buffers and parallel arithmetic.
#
#   use GPU.
#   let gpu be GPU.open().                      # best GPU, or the CPU fallback
#   let x be GPU.nums(gpu, [1.0, 2.0, 3.0]).
#   print(GPU.read(GPU.scale(x, 10.0))).        # [10.0, 20.0, 30.0]
#   print(GPU.dot(x, x)).                       # 14.0
#   GPU.close(gpu).                             # frees everything it owns
#
# Buffers hold 32-bit elements ("f32", "i32" or "u32"), so numbers are rounded
# to single precision on the way in. Every operation returns a new buffer and
# returns before the GPU is done; reading waits. Memory on the device is not
# garbage collected: free buffers, use scope(), or close the device.

use Conversion.

type GpuDevice { id as Int, name as Text, api as Text, kind as Text }
type GpuBuffer { id as Int, device as Int, dtype as Text, length as Int }
type GpuRead { id as Int, length as Int }
type GpuFence { id as Int }

native gpu_devices() as List[Any].
native gpu_problem() as Text.
native gpu_library() as Text.
native gpu_open(choice as Text) as Int.
native gpu_open_index(index as Int) as Int.
native gpu_close(device as Int) as Void.
native gpu_info(device as Int) as Map[Text, Any].
native gpu_stats(device as Int) as Map[Text, Int].
native gpu_flush(device as Int) as Void.
native gpu_finish(device as Int) as Void.
native gpu_buffer_new(device as Int, dtype as Text, length as Int) as Int.
native gpu_buffer_from(device as Int, dtype as Text, values as List[Num]) as Int.
native gpu_buffer_from_ints(device as Int, dtype as Text, values as List[Int]) as Int.
native gpu_buffer_free(buffer as Int) as Void.
native gpu_write(buffer as Int, first as Int, values as List[Num]) as Void.
native gpu_write_ints(buffer as Int, first as Int, values as List[Int]) as Void.
native gpu_copy(target as Int, target_first as Int, source as Int, source_first as Int, count as Int) as Void.
native gpu_read(buffer as Int, first as Int, count as Int) as List[Num].
native gpu_read_ints(buffer as Int, first as Int, count as Int) as List[Int].
native gpu_read_start(buffer as Int, first as Int, count as Int) as Int.
native gpu_read_ready(read as Int) as Bool.
native gpu_read_finish(read as Int) as List[Num].
native gpu_read_finish_ints(read as Int) as List[Int].
native gpu_read_free(read as Int) as Void.
native gpu_scope_begin() as Int.
native gpu_scope_end(scope as Int) as Void.
native gpu_keep(buffer as Int) as Void.
native gpu_fence(device as Int) as Int.
native gpu_fence_done(fence as Int) as Bool.
native gpu_fence_wait(fence as Int) as Void.
native gpu_fence_free(fence as Int) as Void.
native gpu_binary(op as Text, x as Int, y as Int) as Int.
native gpu_unary(op as Text, x as Int, a as Num, b as Num) as Int.
native gpu_axpy(a as Num, x as Int, y as Int) as Int.
native gpu_range(device as Int, count as Int, start as Num, step as Num) as Int.
native gpu_random(device as Int, count as Int, seed as Int) as Int.
native gpu_reduce(op as Text, x as Int, y as Int) as Int.
native gpu_fold(op as Text, x as Int, y as Int) as Num.
native gpu_arg(largest as Bool, x as Int) as Int.
native sqrt(x as Num) as Num.

# --- Devices --------------------------------------------------------------

# One map per device: name, vendor, driver, api, kind, hardware, evidence and
# the limits. The last one is always the CPU reference backend.
function devices() as List[Any]
  return gpu_devices().
end

# Why no GPU could be used, or "" when the WebGPU library and a driver work.
function problem() as Text
  return gpu_problem().
end

# Version and path of the WebGPU library, or "".
function library() as Text
  return gpu_library().
end

function wrap(id as Int) as GpuDevice
  let facts be gpu_info(id).
  return GpuDevice {
    id: id,
    name: Conversion.expect_text(facts["name"]),
    api: Conversion.expect_text(facts["api"]),
    kind: Conversion.expect_text(facts["kind"])
  }.
end

# The best GPU, or the CPU backend when there is none.
function open() as GpuDevice
  return wrap(gpu_open("auto")).
end

# "gpu", "discrete", "integrated", "software" or "cpu"; raises gpu.device when
# there is no such device. "auto" is what open() does.
function open_as(choice as Text) as GpuDevice
  return wrap(gpu_open(choice)).
end

# By position in devices().
function open_index(index as Int) as GpuDevice
  return wrap(gpu_open_index(index)).
end

# Frees the device and everything made on it.
function close(gpu as GpuDevice) as Void
  gpu_close(gpu.id).
end

function info(gpu as GpuDevice) as Map[Text, Any]
  return gpu_info(gpu.id).
end

# bytes, peak_bytes, uploaded, downloaded, buffers, kernels, dispatches, submits
function stats(gpu as GpuDevice) as Map[Text, Int]
  return gpu_stats(gpu.id).
end

function is_cpu(gpu as GpuDevice) as Bool
  return gpu.api == "cpu".
end

# Opens the best device, calls work(gpu), and closes the device even when work
# raises. Returns what work returned.
function with_device(work as Func) as Any
  return run_on("auto", work).
end

function run_on(choice as Text, work as Func) as Any
  let gpu be open_as(choice).
  attempt
    let result be work(gpu).
    close(gpu).
    return result.
  rescue problem as Error
    close(gpu).
    raise problem.
  end
end

# Like with_device(), but when the GPU cannot be opened, runs out of memory or
# is lost, work is called again on the CPU backend. work must be repeatable.
function with_fallback(work as Func) as Any
  attempt
    return run_on("auto", work).
  rescue problem as Error
    if problem.kind == "gpu.device" or problem.kind == "gpu.memory" or problem.kind == "gpu.lost" then
      return run_on("cpu", work).
    end
    raise problem.
  end
end

# --- Buffers --------------------------------------------------------------

function buffer(id as Int, device as Int, dtype as Text, length as Int) as GpuBuffer
  return GpuBuffer { id: id, device: device, dtype: dtype, length: length }.
end

# A buffer of f32 numbers.
function nums(gpu as GpuDevice, values as List[Num]) as GpuBuffer
  return buffer(gpu_buffer_from(gpu.id, "f32", values), gpu.id, "f32", len(values)).
end

# A buffer of i32 integers.
function ints(gpu as GpuDevice, values as List[Int]) as GpuBuffer
  return buffer(gpu_buffer_from_ints(gpu.id, "i32", values), gpu.id, "i32", len(values)).
end

# A buffer of u32 integers, for example pixels.
function words(gpu as GpuDevice, values as List[Int]) as GpuBuffer
  return buffer(gpu_buffer_from_ints(gpu.id, "u32", values), gpu.id, "u32", len(values)).
end

# Zeros. dtype is "f32", "i32" or "u32".
function empty(gpu as GpuDevice, dtype as Text, length as Int) as GpuBuffer
  return buffer(gpu_buffer_new(gpu.id, dtype, length), gpu.id, dtype, length).
end

# start, start + step, start + 2 * step, ...
function range(gpu as GpuDevice, count as Int, start as Num, step as Num) as GpuBuffer
  return buffer(gpu_range(gpu.id, count, start, step), gpu.id, "f32", count).
end

function fill(gpu as GpuDevice, count as Int, value as Num) as GpuBuffer
  return range(gpu, count, value, 0.0).
end

# Uniform in [0, 1). A seed gives the same numbers on every device.
function random(gpu as GpuDevice, count as Int, seed as Int) as GpuBuffer
  return buffer(gpu_random(gpu.id, count, seed), gpu.id, "f32", count).
end

# Freeing twice is allowed, and so is freeing a buffer the GPU still works on.
function free(b as GpuBuffer) as Void
  gpu_buffer_free(b.id).
end

function read(b as GpuBuffer) as List[Num]
  return gpu_read(b.id, 0, b.length).
end

function read_ints(b as GpuBuffer) as List[Int]
  return gpu_read_ints(b.id, 0, b.length).
end

function read_part(b as GpuBuffer, first as Int, count as Int) as List[Num]
  return gpu_read(b.id, first, count).
end

function read_part_ints(b as GpuBuffer, first as Int, count as Int) as List[Int]
  return gpu_read_ints(b.id, first, count).
end

function write(b as GpuBuffer, first as Int, values as List[Num]) as Void
  gpu_write(b.id, first, values).
end

function write_ints(b as GpuBuffer, first as Int, values as List[Int]) as Void
  gpu_write_ints(b.id, first, values).
end

function copy(b as GpuBuffer) as GpuBuffer
  let out be GpuBuffer { id: gpu_buffer_new(b.device, b.dtype, b.length), device: b.device, dtype: b.dtype, length: b.length }.
  gpu_copy(out.id, 0, b.id, 0, b.length).
  return out.
end

function copy_part(target as GpuBuffer, target_first as Int, source as GpuBuffer, source_first as Int, count as Int) as Void
  gpu_copy(target.id, target_first, source.id, source_first, count).
end

# Calls work() and then frees the buffers it made, except those it passed to
# keep(). Scopes nest: a kept buffer belongs to the scope around.
function scope(work as Func) as Any
  let mark be gpu_scope_begin().
  attempt
    let result be work().
    gpu_scope_end(mark).
    return result.
  rescue problem as Error
    gpu_scope_end(mark).
    raise problem.
  end
end

function keep(b as GpuBuffer) as GpuBuffer
  gpu_keep(b.id).
  return b.
end

# --- Asynchronous work ----------------------------------------------------

# Hands recorded work to the GPU now instead of at the next read.
function flush(gpu as GpuDevice) as Void
  gpu_flush(gpu.id).
end

# Waits until the GPU has done everything asked so far.
function finish(gpu as GpuDevice) as Void
  gpu_finish(gpu.id).
end

# Starts a read and returns at once. The result is the buffer as it is now.
function read_later(b as GpuBuffer) as GpuRead
  return GpuRead { id: gpu_read_start(b.id, 0, b.length), length: b.length }.
end

function ready(r as GpuRead) as Bool
  return gpu_read_ready(r.id).
end

# Waits if necessary. A read can be taken once.
function take(r as GpuRead) as List[Num]
  return gpu_read_finish(r.id).
end

function take_ints(r as GpuRead) as List[Int]
  return gpu_read_finish_ints(r.id).
end

function cancel(r as GpuRead) as Void
  gpu_read_free(r.id).
end

# Marks this point in the work.
function fence(gpu as GpuDevice) as GpuFence
  return GpuFence { id: gpu_fence(gpu.id) }.
end

function passed(f as GpuFence) as Bool
  return gpu_fence_done(f.id).
end

function wait(f as GpuFence) as Void
  gpu_fence_wait(f.id).
end

function free_fence(f as GpuFence) as Void
  gpu_fence_free(f.id).
end

# --- Element by element ---------------------------------------------------

function pair(op as Text, x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return buffer(gpu_binary(op, x.id, y.id), x.device, "f32", x.length).
end

function each(op as Text, x as GpuBuffer, a as Num, b as Num) as GpuBuffer
  return buffer(gpu_unary(op, x.id, a, b), x.device, "f32", x.length).
end

function add(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("add", x, y).
end

function sub(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("sub", x, y).
end

function mul(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("mul", x, y).
end

function div(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("div", x, y).
end

function pow(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("pow", x, y).
end

# The smaller of each pair.
function lesser(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("min", x, y).
end

# The larger of each pair.
function greater(x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return pair("max", x, y).
end

# a * x + y
function axpy(a as Num, x as GpuBuffer, y as GpuBuffer) as GpuBuffer
  return buffer(gpu_axpy(a, x.id, y.id), x.device, "f32", x.length).
end

function scale(x as GpuBuffer, factor as Num) as GpuBuffer
  return each("scale", x, factor, 0.0).
end

function shift(x as GpuBuffer, offset as Num) as GpuBuffer
  return each("scale", x, 1.0, offset).
end

function clamp(x as GpuBuffer, low as Num, high as Num) as GpuBuffer
  return each("clamp", x, low, high).
end

function neg(x as GpuBuffer) as GpuBuffer
  return each("neg", x, 0.0, 0.0).
end

function abs(x as GpuBuffer) as GpuBuffer
  return each("abs", x, 0.0, 0.0).
end

function square(x as GpuBuffer) as GpuBuffer
  return each("square", x, 0.0, 0.0).
end

function root(x as GpuBuffer) as GpuBuffer
  return each("sqrt", x, 0.0, 0.0).
end

function exp(x as GpuBuffer) as GpuBuffer
  return each("exp", x, 0.0, 0.0).
end

function log(x as GpuBuffer) as GpuBuffer
  return each("log", x, 0.0, 0.0).
end

function sin(x as GpuBuffer) as GpuBuffer
  return each("sin", x, 0.0, 0.0).
end

function cos(x as GpuBuffer) as GpuBuffer
  return each("cos", x, 0.0, 0.0).
end

function tanh(x as GpuBuffer) as GpuBuffer
  return each("tanh", x, 0.0, 0.0).
end

function sigmoid(x as GpuBuffer) as GpuBuffer
  return each("sigmoid", x, 0.0, 0.0).
end

function relu(x as GpuBuffer) as GpuBuffer
  return each("relu", x, 0.0, 0.0).
end

function floor(x as GpuBuffer) as GpuBuffer
  return each("floor", x, 0.0, 0.0).
end

# --- Reductions -----------------------------------------------------------
# These wait for the GPU and return a number.

function sum(x as GpuBuffer) as Num
  return gpu_fold("sum", x.id, 0).
end

function product(x as GpuBuffer) as Num
  return gpu_fold("product", x.id, 0).
end

function least(x as GpuBuffer) as Num
  return gpu_fold("min", x.id, 0).
end

function greatest(x as GpuBuffer) as Num
  return gpu_fold("max", x.id, 0).
end

function dot(x as GpuBuffer, y as GpuBuffer) as Num
  return gpu_fold("dot", x.id, y.id).
end

function mean(x as GpuBuffer) as Num
  let count as Num be x.length.
  return sum(x) / count.
end

# Euclidean length.
function norm(x as GpuBuffer) as Num
  return sqrt(dot(x, x)).
end

# Index of the first smallest / largest element.
function index_of_least(x as GpuBuffer) as Int
  return gpu_arg(false, x.id).
end

function index_of_greatest(x as GpuBuffer) as Int
  return gpu_arg(true, x.id).
end

# A reduction that stays on the GPU: a buffer of one element. op is "sum",
# "product", "min" or "max".
function reduce(op as Text, x as GpuBuffer) as GpuBuffer
  return buffer(gpu_reduce(op, x.id, 0), x.device, "f32", 1).
end

# --- Checking -------------------------------------------------------------

# The largest difference between two lists, to compare a GPU result with a
# reference.
function difference(xs as List[Num], ys as List[Num]) as Num
  if len(xs) != len(ys) then
    raise "the lists have different lengths".
  end
  let worst as Num be 0.0.
  for i from 0 to len(xs) - 1 do
    let d as Num be xs[i] - ys[i].
    if d < 0.0 then
      set d to -d.
    end
    # written so that NaN counts as a difference
    if not (d <= worst) then
      set worst to d.
    end
  end
  return worst.
end
