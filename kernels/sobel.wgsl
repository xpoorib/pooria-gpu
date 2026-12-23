// Edge strength: the length of the Sobel gradient of the luma, as grey.
struct Params { w: u32, h: u32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

fn luma(x: i32, y: i32) -> i32 {
  let cx = u32(clamp(x, 0, i32(p.w) - 1));
  let cy = u32(clamp(y, 0, i32(p.h) - 1));
  let c = img[cy * p.w + cx];
  return i32(((c >> 24u) * 299u + ((c >> 16u) & 255u) * 587u + ((c >> 8u) & 255u) * 114u) / 1000u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.w || id.y >= p.h) { return; }
  let x = i32(id.x);
  let y = i32(id.y);
  let nw = luma(x - 1, y - 1); let n = luma(x, y - 1); let ne = luma(x + 1, y - 1);
  let w = luma(x - 1, y);                              let e = luma(x + 1, y);
  let sw = luma(x - 1, y + 1); let s = luma(x, y + 1); let se = luma(x + 1, y + 1);
  let gx = (ne + 2 * e + se) - (nw + 2 * w + sw);
  let gy = (sw + 2 * s + se) - (nw + 2 * n + ne);
  let v = u32(min(sqrt(f32(gx * gx + gy * gy)), 255.0) + 0.5);
  let i = id.y * p.w + id.x;
  out[i] = v * 0x01010100u + (img[i] & 255u);
}
