// c = a (rows x inner) * b (inner x cols), row-major. Each workgroup makes one
// 16 x 16 tile of c and stages the tiles of a and b it needs in workgroup
// memory, so global memory is read once per 16 multiply-adds.
struct Params { rows: u32, inner: u32, cols: u32, first_row: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const T = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) at: vec3<u32>,
        @builtin(local_invocation_index) slot: u32) {
  let row = p.first_row + group.y * T + at.y;
  let col = group.x * T + at.x;
  var sum = 0.0;
  for (var k0 = 0u; k0 < p.inner; k0 += T) {
    var va = 0.0;
    var vb = 0.0;
    if (row < p.rows && k0 + at.x < p.inner) { va = a[row * p.inner + k0 + at.x]; }
    if (col < p.cols && k0 + at.y < p.inner) { vb = b[(k0 + at.y) * p.cols + col]; }
    ta[slot] = va;
    tb[slot] = vb;
    workgroupBarrier();
    for (var k = 0u; k < T; k++) { sum += ta[at.y * T + k] * tb[k * T + at.x]; }
    workgroupBarrier();
  }
  if (row < p.rows && col < p.cols) { c[row * p.cols + col] = sum; }
}
