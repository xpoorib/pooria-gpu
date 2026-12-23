# GPUVision: POORIA Vision images on the GPU.
#
#   let photo be Image.load("photo.jpg").
#   let edges be GPUImage.edges(GPUVision.upload(gpu, photo)).
#   Detect.contours(GPUVision.download(edges)) ...
#
# Vision keeps its images in a separate Python process and has no call that
# returns raw pixels, so they travel through a temporary file. That suits
# whole photos, not every frame of a video. Built into bin/pooria-vision-gpu.

use GPU.
use GPUImage.
use Image.
use Files.

function upload(gpu as GpuDevice, img as ImageHandle) as GpuImage
  let folder be Files.temp_dir().
  attempt
    let source be img.
    if img.channels == 4 then
      set source to Image.convert_color(img, "bgra2bgr").
    else if img.channels == 1 then
      set source to Image.convert_color(img, "gray2bgr").
    end
    Image.save(source, Files.join(folder, "in.ppm")).
    if source.id != img.id then
      Image.release(source).
    end
    let out be GPUImage.load_ppm(gpu, Files.join(folder, "in.ppm")).
    Files.remove_all(folder).
    return out.
  rescue problem as Error
    Files.remove_all(folder).
    raise problem.
  end
end

# A colour image in Vision; alpha is dropped.
function download(img as GpuImage) as ImageHandle
  let folder be Files.temp_dir().
  attempt
    GPUImage.save_ppm(img, Files.join(folder, "out.ppm")).
    let out be Image.load(Files.join(folder, "out.ppm")).
    Files.remove_all(folder).
    return out.
  rescue problem as Error
    Files.remove_all(folder).
    raise problem.
  end
end
