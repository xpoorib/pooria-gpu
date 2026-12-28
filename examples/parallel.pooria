# Parallel numbers without writing a kernel: pi from random points and an
# integral, with a read that does not block.
use GPU.
use GPUProfiler.

fix POINTS be 4000000.
fix STEPS be 1000000.

let gpu be GPU.open().
print("computing on " + gpu.name).
GPUProfiler.start(gpu).

# A point is inside the quarter circle when x*x + y*y <= 1, that is when
# 2 - x*x - y*y is at least 1. Clamping to 0..1 and rounding down makes that a
# one or a zero for each point; their sum counts the points inside.
let x be GPU.random(gpu, POINTS, 1).
let y be GPU.random(gpu, POINTS, 2).
let room be GPU.shift(GPU.neg(GPU.add(GPU.square(x), GPU.square(y))), 2.0).
let inside be GPU.reduce("sum", GPU.floor(GPU.clamp(room, 0.0, 1.0))).
let answer be GPU.read_later(inside).

# The program goes on while the GPU counts.
let waited be 0.
while not GPU.ready(answer) do
  set waited to waited + 1.
end
let count be GPU.take(answer)[0].
let points as Num be POINTS.
let pi be 4.0 * count / points.
print("pi is about " + to_text(pi) + " (looked " + to_text(waited + 1) + " times)").
assert(pi > 3.13 and pi < 3.15, "that is not pi").

# The integral of sin over 0..pi by the midpoint rule.
let steps as Num be STEPS.
let width be 3.14159265358979 / steps.
let area be GPU.sum(GPU.sin(GPU.range(gpu, STEPS, width / 2.0, width))) * width.
print("the integral of sin is about " + to_text(area) + " (exactly 2)").
assert(area > 1.99 and area < 2.01, "the integral is wrong").

print("").
print(GPUProfiler.report(gpu)).
print("").
print("buffers in use: " + to_text(GPU.stats(gpu)["bytes"] / 1048576) + " MiB; closing the device frees them").
GPU.close(gpu).
