# Every device of this machine against the CPU reference backend, which is
# plain single-threaded C. Prints a Markdown table.
#
#   make bench
#
# A row is the median of several runs after a first one that compiles the
# kernel. "Compute" rows start with the data on the device and end when the
# device is done; "with transfer" rows start and end with POORIA lists.
use GPU.
use GPUMatrix.
use GPUImage.
use Conversion.
use Collections.
use Strings.
use Time.

type Row { name as Text, times as List[Num] }

fix RUNS be 7.
fix MANY be 4194304.

native round(x as Num) as Int.

let host be GPU.open_as("cpu").
let million be GPU.read(GPU.random(host, 1048576, 9)).
let picture as List[Int] be [].
for i from 0 to 1920 * 1080 - 1 do
  Collections.push(picture, (i * 2654435 % 16777216) * 256 + 255).
end
GPU.close(host).

let names as List[Text] be [].
let rows as List[Row] be [].
let line be 0.

function rounded(x as Num, steps as Num) as Text
  let whole as Num be round(x * steps).
  return to_text(whole / steps).
end

function median(values as List[Num]) as Num
  let sorted be Collections.sort(values).
  return Conversion.expect_num(sorted[len(sorted) / 2]).
end

function once(gpu as GpuDevice, work as Func) as Num
  let start be Time.clock().
  GPU.scope(work).
  GPU.finish(gpu).
  return Time.elapsed(start) * 1000.0.
end

function measure(gpu as GpuDevice, name as Text, work as Func) as Void
  once(gpu, work).
  let times as List[Num] be [].
  let spent be 0.0.
  for i from 1 to RUNS do
    if spent < 3000.0 then           # slow ones get fewer runs
      let t be once(gpu, work).
      Collections.push(times, t).
      set spent to spent + t.
    end
  end
  if line == len(rows) then
    Collections.push(rows, Row { name: name, times: [] }).
  end
  Collections.push(rows[line].times, median(times)).
  set line to line + 1.
end

function run(gpu as GpuDevice) as Void
  set line to 0.
  let x be GPU.random(gpu, MANY, 1).
  let y be GPU.random(gpu, MANY, 2).
  measure(gpu, "compute: a*x + y, 4M numbers", function() as Any
    return GPU.axpy(2.0, x, y).
  end).
  measure(gpu, "compute: sin, 4M numbers", function() as Any
    return GPU.sin(x).
  end).
  measure(gpu, "compute: sum, 4M numbers", function() as Any
    return GPU.sum(x).
  end).
  measure(gpu, "compute: sum, 1024 numbers", function() as Any
    let few be GPU.random(gpu, 1024, 1).
    return GPU.sum(few).
  end).
  for size in [128, 512, 1024] do
    let a be GPUMatrix.random(gpu, size, size, 1, -1.0, 1.0).
    let b be GPUMatrix.random(gpu, size, size, 2, -1.0, 1.0).
    measure(gpu, "compute: matrix product, " + to_text(size) + " x " + to_text(size), function() as Any
      return GPUMatrix.multiply(a, b).
    end).
    GPUMatrix.free(a).
    GPUMatrix.free(b).
  end
  let photo be GPUImage.from_pixels(gpu, 1920, 1080, picture).
  measure(gpu, "compute: 11 x 11 Gaussian blur, 1920 x 1080", function() as Any
    return GPUImage.gaussian_blur(photo, 5).
  end).
  measure(gpu, "compute: Sobel edges, 1920 x 1080", function() as Any
    return GPUImage.edges(photo).
  end).
  measure(gpu, "with transfer: a*x + y, 1M numbers", function() as Any
    return GPU.read(GPU.axpy(2.0, GPU.nums(gpu, million), GPU.nums(gpu, million))).
  end).
  measure(gpu, "with transfer: 11 x 11 blur, 1920 x 1080", function() as Any
    return GPUImage.to_pixels(GPUImage.gaussian_blur(GPUImage.from_pixels(gpu, 1920, 1080, picture), 5)).
  end).
end

let count be len(GPU.devices()).
let imitations be false.
for i from 0 to count - 1 do
  let gpu be GPU.open_index(count - 1 - i).    # the CPU reference first
  Collections.push(names, gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").
  set imitations to imitations or gpu.kind == "software".
  run(gpu).
  GPU.close(gpu).
end

let head be "| milliseconds |".
let rule be "| --- |".
for name in names do
  set head to head + " " + name + " |".
  set rule to rule + " ---: |".
end
print(head).
print(rule).
for row in rows do
  let text be "| " + row.name + " |".
  for i from 0 to len(row.times) - 1 do
    set text to text + " " + rounded(row.times[i], 100.0).
    if i > 0 then
      set text to text + " (" + rounded(row.times[0] / row.times[i], 10.0) + "x)".
    end
    set text to text + " |".
  end
  print(text).
end
if imitations then
  print("").
  print("A software device runs the GPU path on the processor. Its times say nothing about a graphics card.").
end
