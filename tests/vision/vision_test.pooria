# GPUVision against POORIA Vision (OpenCV), on every device. Needs
# `tools/build.sh vision` and Vision's Python packages; run with
# `bin/pooria-vision-gpu run tests/vision/vision_test.por`.
use GPU.
use GPUImage.
use GPUVision.
use Image.
use Filter.
use Files.
use Math.

native list_push(xs as List[Any], v as Any) as List[Any].

let pixels as List[Int] be [].
for i from 0 to 64 * 48 - 1 do
  list_push(pixels, ((i * 37) % 256) * 16777216 + ((i * 91) % 256) * 65536 + ((i * 13) % 256) * 256 + 255).
end

let index be 0.
for device in GPU.devices() do
  let gpu be GPU.open_index(index).
  set index to index + 1.
  print("testing " + gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").
  let mine be GPUImage.from_pixels(gpu, 64, 48, pixels).
  let theirs be GPUVision.download(mine).
  assert(theirs.width == 64 and theirs.height == 48 and theirs.channels == 3, "download").
  assert(to_text(GPUImage.to_pixels(GPUVision.upload(gpu, theirs))) == to_text(pixels), "there and back").

  # OpenCV repeats edges differently, so compare a pixel away from them.
  let soft be GPUImage.box_blur(mine, 1).
  let want be Image.get_pixel(Filter.convolve(theirs, [[1, 1, 1], [1, 1, 1], [1, 1, 1]], true), 20, 20).
  let got be Image.get_pixel(GPUVision.download(soft), 20, 20).
  print("box blur: " + to_text(got) + ", OpenCV: " + to_text(want)).
  assert(to_text(got) == to_text(want), "box blur").

  let gray be Image.to_gray(theirs).
  let wide be GPUImage.to_pixels(GPUVision.upload(gpu, gray)).
  assert(len(wide) == 64 * 48, "gray images too").
  Image.release_all().
  GPU.close(gpu).
end
