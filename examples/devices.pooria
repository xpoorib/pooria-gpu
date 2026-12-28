# What this machine can compute on.
use GPU.
use Conversion.

if GPU.library() == "" then
  print("WebGPU backend: not available (" + GPU.problem() + ")").
else
  print("WebGPU backend: " + GPU.library()).
end

for entry in GPU.devices() do
  let d be Conversion.expect_map(entry).
  print("").
  print(to_text(d["index"]) + ": " + to_text(d["name"])).
  print("   " + to_text(d["kind"]) + ", " + to_text(d["api"]) + ", vendor " + to_text(d["vendor"]) + ", tested: " + to_text(d["evidence"])).
  print("   buffers up to " + to_text(Conversion.expect_int(d["max_buffer_bytes"]) / 1048576) + " MiB, "
    + to_text(d["max_kernel_buffers"]) + " per kernel, workgroups up to " + to_text(d["max_workgroup_size"])).
end

let gpu be GPU.open().
print("").
print("GPU.open() chooses " + gpu.name).
GPU.close(gpu).
