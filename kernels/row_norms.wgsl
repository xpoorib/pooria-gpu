// out[r] = Euclidean length of row r
struct Params { rows: u32, cols: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let r = id.x + id.y * groups.x * 64u;
  if (r >= p.rows) { return; }
  var sum = 0.0;
  for (var c = 0u; c < p.cols; c++) {
    let v = a[r * p.cols + c];
    sum += v * v;
  }
  out[r] = sqrt(sum);
}
