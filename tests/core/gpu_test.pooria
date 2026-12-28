# The POORIA API on every device of this machine. The CPU backend is always
# one of them and comes last. Run with `bin/por-gpu test`.
use GPU.
use GPUMatrix.
use GPUImage.
use GPUKernel.
use GPUProfiler.
use Conversion.
use Collections.
use Strings.
use Math.
use Files.

function close_to(got as Num, want as Num, what as Text) as Void
  assert(Math.abs(got - want) < 0.0001, what + ": " + to_text(got) + " instead of " + to_text(want)).
end

function same(got as List[Num], want as List[Num], what as Text) as Void
  assert(GPU.difference(got, want) < 0.0001, what + ": " + to_text(got)).
end

# Lists compare by identity in POORIA; this compares what is in them.
function equal(got as List[Any], want as List[Any], what as Text) as Void
  assert(to_text(got) == to_text(want), what + ": " + to_text(got) + " instead of " + to_text(want)).
end

# Calls work() and returns the kind of the error it raises.
function raised(work as Func) as Text
  attempt
    work().
  rescue e as Error
    return e.kind.
  end
  return "nothing".
end

fix DOUBLE be "struct Params { factor: f32, count: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.count) { y[id.x] = x[id.x] * p.factor; }
}".

function arithmetic(gpu as GpuDevice) as Void
  let x be GPU.nums(gpu, [1, -2, 3, 4]).
  let y be GPU.nums(gpu, [2.0, 3.0, -1.0, 0.5]).
  same(GPU.read(GPU.add(x, y)), [3.0, 1.0, 2.0, 4.5], "add").
  same(GPU.read(GPU.sub(x, y)), [-1.0, -5.0, 4.0, 3.5], "sub").
  same(GPU.read(GPU.mul(x, y)), [2.0, -6.0, -3.0, 2.0], "mul").
  same(GPU.read(GPU.div(x, y)), [0.5, -0.6666667, -3.0, 8.0], "div").
  same(GPU.read(GPU.pow(x, y)), [1.0, -8.0, 0.3333333, 2.0], "pow").
  same(GPU.read(GPU.lesser(x, y)), [1.0, -2.0, -1.0, 0.5], "lesser").
  same(GPU.read(GPU.greater(x, y)), [2.0, 3.0, 3.0, 4.0], "greater").
  same(GPU.read(GPU.axpy(2.0, x, y)), [4.0, -1.0, 5.0, 8.5], "axpy").
  same(GPU.read(GPU.scale(x, 0.5)), [0.5, -1.0, 1.5, 2.0], "scale").
  same(GPU.read(GPU.shift(x, 1.0)), [2.0, -1.0, 4.0, 5.0], "shift").
  same(GPU.read(GPU.clamp(x, 0.0, 3.0)), [1.0, 0.0, 3.0, 3.0], "clamp").
  same(GPU.read(GPU.neg(x)), [-1.0, 2.0, -3.0, -4.0], "neg").
  same(GPU.read(GPU.abs(x)), [1.0, 2.0, 3.0, 4.0], "abs").
  same(GPU.read(GPU.square(x)), [1.0, 4.0, 9.0, 16.0], "square").
  same(GPU.read(GPU.root(GPU.square(x))), [1.0, 2.0, 3.0, 4.0], "root").
  same(GPU.read(GPU.relu(x)), [1.0, 0.0, 3.0, 4.0], "relu").
  same(GPU.read(GPU.floor(y)), [2.0, 3.0, -1.0, 0.0], "floor").
  same(GPU.read(GPU.log(GPU.exp(x))), [1.0, -2.0, 3.0, 4.0], "log and exp").
  let turn be GPU.add(GPU.square(GPU.sin(y)), GPU.square(GPU.cos(y))).
  assert(GPU.difference(GPU.read(turn), [1.0, 1.0, 1.0, 1.0]) < 0.001, "sin and cos").
  same(GPU.read(GPU.tanh(x)), [0.7615942, -0.9640276, 0.9950548, 0.9993293], "tanh").
  same(GPU.read(GPU.sigmoid(x)), [0.7310586, 0.1192029, 0.9525741, 0.9820138], "sigmoid").
  close_to(GPU.sum(x), 6.0, "sum").
  close_to(GPU.product(x), -24.0, "product").
  close_to(GPU.least(x), -2.0, "least").
  close_to(GPU.greatest(x), 4.0, "greatest").
  close_to(GPU.mean(x), 1.5, "mean").
  close_to(GPU.dot(x, y), -5.0, "dot").
  close_to(GPU.norm(x), 5.4772256, "norm").
  assert(GPU.index_of_least(x) == 1 and GPU.index_of_greatest(x) == 3, "index of").
  same(GPU.read(GPU.reduce("sum", x)), [6.0], "a reduction on the device").
  same(GPU.read(GPU.range(gpu, 4, 1.0, 0.5)), [1.0, 1.5, 2.0, 2.5], "range").
  same(GPU.read(GPU.fill(gpu, 3, 7.0)), [7.0, 7.0, 7.0], "fill").
  let r be GPU.random(gpu, 10000, 42).
  assert(GPU.least(r) >= 0.0 and GPU.greatest(r) < 1.0, "random range").
  assert(Math.abs(GPU.mean(r) - 0.5) < 0.02, "random mean").
  assert(raised(function() as Void
    GPU.add(x, r).
  end) == "gpu.value", "lengths differ").
end

function buffers(gpu as GpuDevice) as Void
  let i be GPU.ints(gpu, [1, -2, 2147483647]).
  equal(GPU.read_ints(i), [1, -2, 2147483647], "i32").
  let w be GPU.words(gpu, [0, 4294967295]).
  equal(GPU.read_ints(w), [0, 4294967295], "u32").
  assert(raised(function() as Void
    GPU.ints(gpu, [2147483648]).
  end) == "gpu.value", "i32 overflow").
  assert(raised(function() as Void
    GPU.words(gpu, [-1]).
  end) == "gpu.value", "u32 below zero").
  assert(raised(function() as Void
    GPU.read(i).
  end) == "gpu.value", "numbers from an integer buffer").
  assert(raised(function() as Void
    GPU.add(i, i).
  end) == "gpu.value", "arithmetic on integers").
  let b be GPU.empty(gpu, "f32", 5).
  GPU.write(b, 1, [1.5, 2.5]).
  equal(GPU.read(b), [0.0, 1.5, 2.5, 0.0, 0.0], "a write in the middle").
  equal(GPU.read_part(b, 1, 2), [1.5, 2.5], "a read in the middle").
  GPU.write_ints(i, 0, [9]).
  equal(GPU.read_part_ints(i, 0, 2), [9, -2], "writing integers").
  let c be GPU.copy(b).
  GPU.write(b, 1, [0.0]).
  assert(GPU.read(c)[1] == 1.5, "a copy is separate").
  GPU.copy_part(b, 3, c, 1, 2).
  equal(GPU.read(b), [0.0, 0.0, 2.5, 1.5, 2.5], "copying a part").
  assert(raised(function() as Void
    GPU.read_part(b, 4, 2).
  end) == "gpu.value", "reading past the end").
  assert(raised(function() as Void
    GPU.nums(gpu, []).
  end) == "gpu.value", "an empty buffer").
  GPU.free(c).
  GPU.free(c).
  assert(raised(function() as Void
    GPU.read(c).
  end) == "handle", "reading a freed buffer").
  let d be GPU.nums(gpu, [1.0]).
  assert(d.id != c.id, "a handle is not reused").
end

function asynchronous(gpu as GpuDevice) as Void
  let x be GPU.range(gpu, 1000, 0.0, 1.0).
  let y be GPU.square(x).
  let later be GPU.read_later(y).
  let marker be GPU.fence(gpu).
  GPU.write(y, 0, [-1.0]).
  GPU.wait(marker).
  assert(GPU.passed(marker), "a fence stays passed").
  GPU.free_fence(marker).
  while not GPU.ready(later) do
  end
  let values be GPU.take(later).
  assert(values[0] == 0.0 and values[999] == 998001.0, "the values when the read began").
  assert(raised(function() as Void
    GPU.take(later).
  end) == "handle", "a read can be taken once").
  GPU.cancel(GPU.read_later(y)).
  GPU.flush(gpu).
  GPU.finish(gpu).
end

function scopes(gpu as GpuDevice) as Void
  let before be GPU.stats(gpu)["buffers"].
  let x be GPU.nums(gpu, [3.0, 4.0]).
  let kept be GPU.nums(gpu, [0.0]).
  let length be Conversion.expect_num(GPU.scope(function() as Num
    set kept to GPU.keep(GPU.reduce("sum", GPU.square(x))).
    GPU.scope(function() as Void
      GPU.square(x).
      GPU.keep(GPU.square(x)).
    end).
    assert(GPU.stats(gpu)["buffers"] == before + 5, "the kept buffer is in the outer scope").
    return GPU.norm(x).
  end)).
  close_to(length, 5.0, "the value of a scope").
  equal(GPU.read(kept), [25.0], "a kept buffer").
  assert(GPU.stats(gpu)["buffers"] == before + 3, "a scope frees its buffers").
  assert(raised(function() as Void
    GPU.scope(function() as Void
      GPU.square(x).
      raise "stop".
    end).
  end) == "error", "an error leaves a scope").
  assert(GPU.stats(gpu)["buffers"] == before + 3, "a scope that failed frees its buffers").
end

function matrices(gpu as GpuDevice) as Void
  let a be GPUMatrix.from_rows(gpu, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).
  let b be GPUMatrix.from_list(gpu, 3, 2, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).
  equal(GPUMatrix.to_rows(GPUMatrix.multiply(a, b)), [[58.0, 64.0], [139.0, 154.0]], "multiply").
  equal(GPUMatrix.to_rows(GPUMatrix.transpose(a)), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], "transpose").
  equal(GPUMatrix.to_list(GPUMatrix.add_row(a, GPU.nums(gpu, [10.0, 20.0, 30.0]))), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0], "add_row").
  same(GPU.read(GPUMatrix.row_norms(a)), [3.7416574, 8.7749644], "row_norms").
  equal(GPU.read(GPUMatrix.apply(a, GPU.nums(gpu, [1.0, 0.0, -1.0]))), [-2.0, -2.0], "apply").
  equal(GPUMatrix.to_list(GPUMatrix.sub(GPUMatrix.add(a, a), GPUMatrix.scale(a, 2.0))), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "add, sub, scale").
  let r be GPUMatrix.random(gpu, 40, 40, 7, -1.0, 1.0).
  equal(GPUMatrix.to_list(GPUMatrix.multiply(r, GPUMatrix.identity(gpu, 40))), GPUMatrix.to_list(r), "identity").
  attempt
    GPUMatrix.multiply(a, a).
    raise "unreachable".
  rescue e as Error
    assert(Strings.contains(e.message, "cannot multiply 2 x 3 by 2 x 3"), e.message).
  end
end

function images(gpu as GpuDevice) as Void
  let img be GPUImage.from_pixels(gpu, 2, 2, [0xff0000ff, 0x00ff0080, 0x0000ffff, 0x64646400]).
  equal(GPUImage.to_pixels(GPUImage.grayscale(img)), [0x4c4c4cff, 0x95959580, 0x1d1d1dff, 0x64646400], "grayscale").
  equal(GPUImage.to_pixels(GPUImage.invert(img)), [0x00ffffff, 0xff00ff80, 0xffff00ff, 0x9b9b9b00], "invert").
  equal(GPUImage.to_pixels(GPUImage.threshold(img, 100)), [0x000000ff, 0xffffff80, 0x000000ff, 0xffffff00], "threshold").
  equal(GPUImage.to_pixels(GPUImage.adjust(img, 10.0, 1.0)), [0xff0a0aff, 0x0aff0a80, 0x0a0affff, 0x6e6e6e00], "adjust").
  equal(GPUImage.to_pixels(GPUImage.resize(img, 1, 1)), [0x595959a0], "resize").
  equal(GPUImage.to_pixels(GPUImage.resize_nearest(img, 4, 1)), [0x0000ffff, 0x0000ffff, 0x64646400, 0x64646400], "resize_nearest").
  let flat be GPUImage.from_pixels(gpu, 3, 1, [0x808080ff, 0x808080ff, 0x808080ff]).
  let grey be GPUImage.to_pixels(flat).
  equal(GPUImage.to_pixels(GPUImage.gaussian_blur(flat, 3)), grey, "a blur keeps a flat image").
  equal(GPUImage.to_pixels(GPUImage.box_blur(flat, 2)), grey, "so does a box blur").
  equal(GPUImage.to_pixels(GPUImage.sharpen(flat)), grey, "and sharpen").
  equal(GPUImage.to_pixels(GPUImage.edges(flat)), [0x000000ff, 0x000000ff, 0x000000ff], "a flat image has no edges").
  let path be Files.temp_file().
  let opaque be GPUImage.from_pixels(gpu, 3, 2, [0x010203ff, 0x040506ff, 0x070809ff, 0x0a0b0cff, 0xfdfeffff, 0x00ff00ff]).
  GPUImage.save_ppm(opaque, path).
  let back be GPUImage.load_ppm(gpu, path).
  assert(back.width == 3 and back.height == 2, "the size of a PPM file").
  equal(GPUImage.to_pixels(back), GPUImage.to_pixels(opaque), "a PPM file").
  Files.write(path, "P6 # a comment\n 9 9 255\nxx").
  assert(raised(function() as Void
    GPUImage.load_ppm(gpu, path).
  end) == "error", "a PPM file that is cut short").
  Files.remove(path).
  assert(raised(function() as Void
    GPUImage.convolve(img, [1.0, 1.0], 2, 1, 0.0).
  end) == "gpu.value", "an even filter").
end

function kernels(gpu as GpuDevice) as Void
  let x be GPU.range(gpu, 100, 0.0, 1.0).
  let y be GPU.empty(gpu, "f32", 100).
  let k be GPUKernel.make_with_fallback(gpu, "double", DOUBLE, function(buffers as List[GpuBuffer], params as List[Num]) as Void
    let out as List[Num] be [].
    for v in GPU.read(buffers[0]) do
      Collections.push(out, v * params[0]).
    end
    GPU.write(buffers[1], 0, out).
  end).
  GPUKernel.run(k, [x, y], "fu", [2.5, 100], GPUKernel.groups(100, 64)).
  assert(GPU.read(y)[99] == 247.5 and GPU.read(y)[0] == 0.0, "a kernel or its fallback").
  if GPU.is_cpu(gpu) then
    assert(raised(function() as Void
      GPUKernel.make(gpu, "double", DOUBLE).
    end) == "gpu.unsupported", "WGSL on the CPU backend").
  else
    assert(raised(function() as Void
      GPUKernel.run(k, [x, y], "fu", [2.5, 100], 0).
    end) == "gpu.kernel", "no workgroups").
    assert(raised(function() as Void
      GPUKernel.run(k, [x, y], "f", [2.5], 1).
    end) == "nothing", "a uniform block is padded with zeros").
    assert(raised(function() as Void
      GPUKernel.run(k, [x, y], "fu", [2.5, -1], 1).
    end) == "gpu.kernel", "a parameter that does not fit").
    attempt
      GPUKernel.make(gpu, "wrong", "fn main() { let x = ; }").
      raise "unreachable".
    rescue e as Error
      assert(e.kind == "gpu.kernel" and Strings.contains(e.message, "wgsl:1:21"), "the compiler's message: " + e.message).
    end
    GPUKernel.free(k).
    assert(raised(function() as Void
      GPUKernel.run(k, [x, y], "fu", [2.5, 100], 2).
    end) == "handle", "a freed kernel").
  end
end

function profiler(gpu as GpuDevice) as Void
  GPUProfiler.start(gpu).
  let x be GPU.random(gpu, 100000, 1).
  for i from 1 to 5 do
    GPU.square(x).
  end
  let rows be GPUProfiler.rows(gpu).
  assert(len(rows) == 2, "two kinds of operation").
  for row in rows do
    let facts be Conversion.expect_map(row).
    if facts["name"] == "square" then
      assert(facts["calls"] == 5, "five calls").
      assert(Conversion.expect_num(facts["total_ms"]) >= Conversion.expect_num(facts["max_ms"]), "times add up").
    end
  end
  assert(Strings.contains(GPUProfiler.report(gpu), "square"), "a report").
  GPUProfiler.stop(gpu).
end

let all be GPU.devices().
assert(Conversion.expect_map(all[len(all) - 1])["kind"] == "cpu", "the CPU backend is always there").
for i from 0 to len(all) - 1 do
  let gpu be GPU.open_index(i).
  print("testing " + gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").
  arithmetic(gpu).
  buffers(gpu).
  asynchronous(gpu).
  scopes(gpu).
  matrices(gpu).
  images(gpu).
  kernels(gpu).
  profiler(gpu).
  let last be GPU.nums(gpu, [1.0]).
  GPU.close(gpu).
  GPU.close(gpu).
  assert(raised(function() as Void
    GPU.read(last).
  end) == "handle", "closing a device frees its buffers").
  assert(raised(function() as Void
    GPU.nums(gpu, [1.0]).
  end) == "handle", "a closed device").
end

# Buffers of two devices do not mix.
let one be GPU.open_as("cpu").
let two be GPU.open_as("cpu").
assert(raised(function() as Void
  GPU.add(GPU.nums(one, [1.0]), GPU.nums(two, [1.0])).
end) == "gpu.value", "buffers of two devices").
GPU.close(one).
equal(GPU.read(GPU.nums(two, [5.0])), [5.0], "the other device still works").
GPU.close(two).

assert(raised(function() as Void
  GPU.open_as("quantum").
end) == "gpu.value", "an unknown choice").

# The device is closed when the work raises, and work that cannot run on the
# GPU runs again on the CPU.
let used be GPU.open_as("cpu").
assert(raised(function() as Void
  GPU.with_device(function(gpu as GpuDevice) as Void
    set used to gpu.
    raise "stop".
  end).
end) == "error", "with_device passes errors on").
assert(raised(function() as Void
  GPU.stats(used).
end) == "handle", "with_device closes the device").
let tries be 0.
let answer be GPU.with_fallback(function(gpu as GpuDevice) as Num
  set tries to tries + 1.
  if tries == 1 then
    GPU.empty(gpu, "f32", 1000000000000).
  end
  assert(GPU.is_cpu(gpu), "the second try is on the CPU").
  return GPU.sum(GPU.fill(gpu, 10, 2.0)).
end).
assert(answer == 20.0 and tries == 2, "with_fallback").
print("ok").
