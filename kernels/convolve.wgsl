// Weighted sum of the kw x kh neighbourhood (correlation, as image libraries
// define filters). Edges are clamped; alpha is copied.
struct Params { w: u32, h: u32, kw: u32, kh: u32, bias: f32, first_row: u32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y + p.first_row;
  if (x >= p.w || y >= p.h) { return; }
  var sum = vec3<f32>(p.bias);
  for (var j = 0u; j < p.kh; j++) {
    let sy = u32(clamp(i32(y + j) - i32(p.kh / 2u), 0, i32(p.h) - 1));
    for (var i = 0u; i < p.kw; i++) {
      let sx = u32(clamp(i32(x + i) - i32(p.kw / 2u), 0, i32(p.w) - 1));
      let c = img[sy * p.w + sx];
      let rgb = vec3<f32>(f32(c >> 24u), f32((c >> 16u) & 255u), f32((c >> 8u) & 255u));
      sum += rgb * weights[j * p.kw + i];
    }
  }
  let v = vec3<u32>(clamp(sum, vec3<f32>(0.0), vec3<f32>(255.0)) + 0.5);
  out[y * p.w + x] = (v.x << 24u) | (v.y << 16u) | (v.z << 8u) | (img[y * p.w + x] & 255u);
}
