# GPUProfiler: how long each kind of operation takes on the device.
#
#   GPUProfiler.start(gpu).
#   ... work ...
#   print(GPUProfiler.report(gpu)).
#
# Times come from the GPU's own timestamps when the driver has them. Otherwise
# every operation is submitted alone and timed from the host, which includes
# the cost of submitting and makes the program slower.

use GPU.
use Conversion.
use Strings.

native gpu_profile_start(device as Int) as Void.
native gpu_profile_stop(device as Int) as Void.
native gpu_profile_rows(device as Int) as List[Any].
native round(x as Num) as Int.

# Starts over: earlier results are dropped.
function start(gpu as GpuDevice) as Void
  gpu_profile_start(gpu.id).
end

function stop(gpu as GpuDevice) as Void
  gpu_profile_stop(gpu.id).
end

# "gpu" when times come from the device's timestamps, "host" otherwise.
function clock_source(gpu as GpuDevice) as Text
  if Conversion.expect_bool(GPU.info(gpu)["timestamps"]) then
    return "gpu".
  end
  return "host".
end

# Maps with name, calls, total_ms, min_ms and max_ms, slowest first. Waits for
# the work still running.
function rows(gpu as GpuDevice) as List[Any]
  return gpu_profile_rows(gpu.id).
end

function pad(text as Text, width as Int) as Text
  if len(text) >= width then
    return text.
  end
  return text + Strings.repeat(" ", width - len(text)).
end

function ms(value as Num) as Text
  let thousandths as Num be round(value * 1000.0).
  return to_text(thousandths / 1000.0).
end

function report(gpu as GpuDevice) as Text
  let out be pad("operation (" + clock_source(gpu) + " time)", 28) + pad("calls", 8) + pad("total ms", 12) + "slowest ms".
  for row in rows(gpu) do
    let facts be Conversion.expect_map(row).
    set out to out + "\n" + pad(to_text(facts["name"]), 28) + pad(to_text(facts["calls"]), 8)
      + pad(ms(Conversion.expect_num(facts["total_ms"])), 12) + ms(Conversion.expect_num(facts["max_ms"])).
  end
  return out.
end
