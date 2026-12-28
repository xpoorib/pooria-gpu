# GPUGraphics: POORIA Graphics images on the GPU.
#
#   let fast be GPUGraphics.upload(gpu, img).
#   let out be GPUGraphics.download(GPUImage.edges(fast)).
#   Image.save(out, "edges.png").
#
# Graphics itself draws in software; this moves its images to the GPU for
# filtering and back. Built into bin/por-gpu-full.

use GPU.
use GPUImage.
use Image.

native list_push(xs as List[Any], v as Any) as List[Any].

function upload(gpu as GpuDevice, img as Image) as GpuImage
  return GPUImage.from_pixels(gpu, img.width, img.height, Image.pixels(img)).
end

function download(img as GpuImage) as Image
  return Image.from_pixels(img.width, img.height, GPUImage.to_pixels(img)).
end

# Exactly Image.blur() for opaque images: the mean of the neighbourhood,
# rounded down. (GPUImage.box_blur() rounds to nearest.)
function blur(img as GpuImage, radius as Int) as GpuImage
  let side be 2 * radius + 1.
  let count as Num be side * side.
  let weights as List[Num] be [].
  for i from 1 to side * side do
    list_push(weights, 1.0 / count).
  end
  # Filters add 0.5 before they round down. Taking back a little less than
  # that leaves whole means whole when 1 / count is not exact.
  return GPUImage.convolve(img, weights, side, side, 0.5 / count - 0.5).
end
