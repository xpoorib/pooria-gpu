# GPUImage: filters on 0xRRGGBBAA pixels, the packing POORIA Graphics uses.
#
#   let img be GPUImage.load_ppm(gpu, "in.ppm").
#   GPUImage.save_ppm(GPUImage.edges(GPUImage.gaussian_blur(img, 2)), "out.ppm").
#
# Every filter returns a new image and keeps the alpha channel. Pixels beyond
# the edge repeat the edge.

use GPU.
use Binary.
use Conversion.

type GpuImage { width as Int, height as Int, data as GpuBuffer }

native gpu_pixels(op as Text, image as Int, a as Num, b as Num) as Int.
native gpu_convolve(image as Int, width as Int, height as Int, weights as Int, weights_width as Int, weights_height as Int, bias as Num) as Int.
native gpu_sobel(image as Int, width as Int, height as Int) as Int.
native gpu_resize(image as Int, width as Int, height as Int, new_width as Int, new_height as Int, smooth as Bool) as Int.
native list_push(xs as List[Any], v as Any) as List[Any].
native exp(x as Num) as Num.

function of(data as GpuBuffer, width as Int, height as Int) as GpuImage
  if width < 1 or height < 1 or width * height != data.length then
    raise "a " + to_text(width) + " x " + to_text(height) + " image does not fit " + to_text(data.length) + " pixels".
  end
  return GpuImage { width: width, height: height, data: data }.
end

function result(img as GpuImage, id as Int, width as Int, height as Int) as GpuImage
  return of(GPU.buffer(id, img.data.device, "u32", width * height), width, height).
end

# Row after row, 0xRRGGBBAA.
function from_pixels(gpu as GpuDevice, width as Int, height as Int, pixels as List[Int]) as GpuImage
  return of(GPU.words(gpu, pixels), width, height).
end

function to_pixels(img as GpuImage) as List[Int]
  return GPU.read_ints(img.data).
end

function free(img as GpuImage) as Void
  GPU.free(img.data).
end

# --- Filters --------------------------------------------------------------

function pixelwise(op as Text, img as GpuImage, a as Num, b as Num) as GpuImage
  return result(img, gpu_pixels(op, img.data.id, a, b), img.width, img.height).
end

function grayscale(img as GpuImage) as GpuImage
  return pixelwise("gray", img, 0.0, 0.0).
end

function invert(img as GpuImage) as GpuImage
  return pixelwise("invert", img, 0.0, 0.0).
end

# White where the luminance is at least level (0..255), black elsewhere.
function threshold(img as GpuImage, level as Int) as GpuImage
  return pixelwise("threshold", img, level, 0.0).
end

# brightness is added (-255..255); contrast 1.0 changes nothing.
function adjust(img as GpuImage, brightness as Num, contrast as Num) as GpuImage
  return pixelwise("adjust", img, brightness, contrast).
end

# Any filter: weights row after row, width and height odd. bias is added to
# the weighted sum.
function convolve(img as GpuImage, weights as List[Num], width as Int, height as Int, bias as Num) as GpuImage
  let device be GpuDevice { id: img.data.device, name: "", api: "", kind: "" }.
  let w be GPU.nums(device, weights).
  let id be gpu_convolve(img.data.id, img.width, img.height, w.id, width, height, bias).
  GPU.free(w).
  return result(img, id, img.width, img.height).
end

# The mean of the (2 * radius + 1) squared neighbourhood.
function box_blur(img as GpuImage, radius as Int) as GpuImage
  let side be 2 * radius + 1.
  let count as Num be side * side.
  let weights as List[Num] be [].
  for i from 1 to side * side do
    list_push(weights, 1.0 / count).
  end
  return convolve(img, weights, side, side, 0.0).
end

# sigma is radius / 2.
function gaussian_blur(img as GpuImage, radius as Int) as GpuImage
  if radius < 1 then
    raise "the blur radius must be at least 1".
  end
  let reach as Num be radius.
  let weights as List[Num] be [].
  let total as Num be 0.0.
  for y from -radius to radius do
    for x from -radius to radius do
      let square as Num be x * x + y * y.
      let w be exp(-2.0 * square / (reach * reach)).
      list_push(weights, w).
      set total to total + w.
    end
  end
  for i from 0 to len(weights) - 1 do
    set weights[i] to weights[i] / total.
  end
  return convolve(img, weights, 2 * radius + 1, 2 * radius + 1, 0.0).
end

function sharpen(img as GpuImage) as GpuImage
  return convolve(img, [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0], 3, 3, 0.0).
end

# The Sobel gradient of the luminance.
function edges(img as GpuImage) as GpuImage
  return result(img, gpu_sobel(img.data.id, img.width, img.height), img.width, img.height).
end

# Bilinear.
function resize(img as GpuImage, width as Int, height as Int) as GpuImage
  return result(img, gpu_resize(img.data.id, img.width, img.height, width, height, true), width, height).
end

function resize_nearest(img as GpuImage, width as Int, height as Int) as GpuImage
  return result(img, gpu_resize(img.data.id, img.width, img.height, width, height, false), width, height).
end

# --- Files ----------------------------------------------------------------
# Binary PPM (P6): no compression and no alpha, but every image tool, POORIA
# Graphics and POORIA Vision read it.

function save_ppm(img as GpuImage, path as Text) as Void
  let bytes be Binary.str_bytes("P6\n" + to_text(img.width) + " " + to_text(img.height) + "\n255\n").
  for c in to_pixels(img) do
    list_push(bytes, c / 16777216).
    list_push(bytes, c / 65536 % 256).
    list_push(bytes, c / 256 % 256).
  end
  let file be Binary.open(path, "write").
  Binary.write(file, bytes).
  Binary.close(file).
end

function load_ppm(gpu as GpuDevice, path as Text) as GpuImage
  let file be Binary.open(path, "read").
  let bytes as List[Int] be [].
  attempt
    let part be Binary.read(file, 1048576).
    while len(part) > 0 do
      for b in part do
        list_push(bytes, Conversion.expect_int(b)).
      end
      set part to Binary.read(file, 1048576).
    end
    Binary.close(file).
  rescue problem as Error
    Binary.close(file).
    raise problem.
  end
  # "P6", then width, height and maximum, separated by blanks and # comments
  let facts as List[Int] be [].
  let at be 2.
  while len(facts) < 3 and at < len(bytes) do
    if bytes[at] == 35 then
      while at < len(bytes) and bytes[at] != 10 do
        set at to at + 1.
      end
    else if bytes[at] >= 48 and bytes[at] <= 57 then
      let value be 0.
      while at < len(bytes) and bytes[at] >= 48 and bytes[at] <= 57 and value < 100000 do
        set value to value * 10 + bytes[at] - 48.
        set at to at + 1.
      end
      list_push(facts, value).
    else
      set at to at + 1.
    end
  end
  set at to at + 1.
  if len(facts) < 3 or bytes[0] != 80 or bytes[1] != 54 or facts[2] != 255 then
    raise path + " is not a binary PPM file with 8-bit channels".
  end
  if len(bytes) - at < facts[0] * facts[1] * 3 then
    raise path + " is cut short".
  end
  let pixels as List[Int] be [].
  for i from 0 to facts[0] * facts[1] - 1 do
    let p be at + 3 * i.
    list_push(pixels, bytes[p] * 16777216 + bytes[p + 1] * 65536 + bytes[p + 2] * 256 + 255).
  end
  return from_pixels(gpu, facts[0], facts[1], pixels).
end
