# Image processing: draws a test picture, blurs it, finds its edges and halves
# it, and checks every step against the CPU backend.
#
#   bin/por-gpu run examples/image.por            # writes examples/*.ppm
use GPU.
use GPUImage.
use Collections.

fix WIDTH be 320.
fix HEIGHT be 200.

# A disc on a gradient, with stripes.
function picture() as List[Int]
  let pixels as List[Int] be [].
  for y from 0 to HEIGHT - 1 do
    for x from 0 to WIDTH - 1 do
      let red be x * 255 / WIDTH.
      let green be y * 255 / HEIGHT.
      let blue be 90.
      let dx be x - 160.
      let dy be y - 100.
      if dx * dx + dy * dy < 3600 then
        set red to 250.
        set green to 210.
        set blue to 60.
      else if (x + y) / 12 % 2 == 0 then
        set blue to 160.
      end
      Collections.push(pixels, red * 16777216 + green * 65536 + blue * 256 + 255).
    end
  end
  return pixels.
end

# How far apart two pictures are in their worst channel.
function worst_channel(a as List[Int], b as List[Int]) as Int
  let worst be 0.
  for i from 0 to len(a) - 1 do
    let p be a[i].
    let q be b[i].
    while p > 0 or q > 0 do
      let d be p % 256 - q % 256.
      if d < 0 then
        set d to -d.
      end
      if d > worst then
        set worst to d.
      end
      set p to p / 256.
      set q to q / 256.
    end
  end
  return worst.
end

let gpu be GPU.open().
let cpu be GPU.open_as("cpu").
print("filtering on " + gpu.name).

let pixels be picture().
let on_gpu be GPUImage.from_pixels(gpu, WIDTH, HEIGHT, pixels).
let on_cpu be GPUImage.from_pixels(cpu, WIDTH, HEIGHT, pixels).

function check(name as Text, a as GpuImage, b as GpuImage) as Void
  let worst be worst_channel(GPUImage.to_pixels(a), GPUImage.to_pixels(b)).
  print(name + ": " + to_text(a.width) + " x " + to_text(a.height) + ", off by at most " + to_text(worst) + " of 255").
  assert(worst <= 1, name + " disagrees with the CPU backend").
  GPUImage.save_ppm(a, "examples/" + name + ".ppm").
end

check("original", on_gpu, on_cpu).
check("grayscale", GPUImage.grayscale(on_gpu), GPUImage.grayscale(on_cpu)).
check("blurred", GPUImage.gaussian_blur(on_gpu, 4), GPUImage.gaussian_blur(on_cpu, 4)).
check("edges", GPUImage.edges(GPUImage.gaussian_blur(on_gpu, 2)), GPUImage.edges(GPUImage.gaussian_blur(on_cpu, 2))).
check("half", GPUImage.resize(on_gpu, WIDTH / 2, HEIGHT / 2), GPUImage.resize(on_cpu, WIDTH / 2, HEIGHT / 2)).

GPU.close(gpu).
GPU.close(cpu).
